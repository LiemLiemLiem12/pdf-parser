"""Application Service implementing IScopedMatchingUseCase."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from ats_api.exceptions import (
    CandidateNotFoundInScopeError,
    MatchSnapshotNotFoundError,
    ScopeJDNotFoundError,
    ScopeNotFoundError,
)
from ats_api.ports.inbound.scoped_matching_use_case import (
    IScopedMatchingUseCase,
    ScopedMatchOutcome,
)
from ats_api.ports.outbound.scope_workspace_port import (
    ICandidateIndexRegistryPort,
    IScopeWorkspacePort,
    ScopeRef,
)
from matching_engine.domain.entities.candidate import SearchWeights
from matching_engine.domain.entities.job_description import JobDescription
from matching_engine.domain.entities.match_result import MatchResult
from matching_engine.domain.exceptions import EmptyCandidatePoolError
from matching_engine.domain.normalization.skill_normalizer import SkillNormalizer
from matching_engine.domain.scoring.hybrid_scorer import HybridScorer
from matching_engine.ports.inbound.matching_service import MatchingService
from matching_engine.ports.outbound.candidate_repository import ICandidateRepository
from matching_engine.ports.outbound.encoder_port import ITextEncoderPort
from matching_engine.ports.outbound.reranker_port import IRerankerPort
from matching_engine.ports.outbound.taxonomy_repository import ITaxonomyRepository


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


class ScopedMatchingService(IScopedMatchingUseCase):
    """Executes CV-JD matching strictly within `result/{batch_id}/{position_id}/`."""

    def __init__(
        self,
        *,
        workspace: IScopeWorkspacePort,
        index_registry: ICandidateIndexRegistryPort,
        encoder_port: ITextEncoderPort,
        scorer: HybridScorer,
        normalizer: SkillNormalizer,
        taxonomy_repository: ITaxonomyRepository | None = None,
        reranker_port: IRerankerPort | None = None,
    ) -> None:
        self._workspace = workspace
        self._index_registry = index_registry
        self._encoder = encoder_port
        self._scorer = scorer
        self._normalizer = normalizer
        self._taxonomy_repo = taxonomy_repository
        self._reranker = reranker_port

    def match_scope(
        self,
        *,
        internship_batch_id: str,
        position_id: str,
        top_k: int = 10,
        coarse_top_n: int = 50,
        use_reranker: bool = False,
        weights_override: SearchWeights | None = None,
        candidate_cv_ids: Sequence[str] | None = None,
        min_score: float | None = None,
        include_profile_summary: bool = True,
        strict_non_empty: bool = False,
    ) -> ScopedMatchOutcome:
        scope, jd = self._load_scope_and_jd(internship_batch_id, position_id)

        effective_weights = weights_override or self._scorer.weights
        weights_dict = {
            "skills": float(effective_weights.skills),
            "experience": float(effective_weights.experience),
            "role": float(effective_weights.role),
        }

        with self._index_registry.scope_lock(scope):
            repo = self._index_registry.get_repository(scope)
            total_candidates = repo.count()
            if total_candidates == 0:
                if strict_non_empty:
                    raise EmptyCandidatePoolError(
                        f"Scope '{scope.internship_batch_id}/{scope.position_id}' has no indexed CVs."
                    )
                now_iso = _utc_now_iso()
                empty_outcome = ScopedMatchOutcome(
                    internship_batch_id=scope.internship_batch_id,
                    position_id=scope.position_id,
                    jd_id=jd.jd_id,
                    total_candidates_in_scope=0,
                    returned_count=0,
                    matched_at_utc=now_iso,
                    use_reranker=use_reranker,
                    weights_used=weights_dict,
                    results=(),
                )
                self._workspace.write_latest_match(scope, self._outcome_to_dict(empty_outcome))
                return empty_outcome

            service = self._build_matching_service(repo)
            cv_id_set = set(candidate_cv_ids) if candidate_cv_ids is not None else None
            raw_matches = service.match(
                jd=jd,
                top_k=top_k,
                coarse_top_n=coarse_top_n,
                use_reranker=use_reranker,
                candidate_cv_ids=cv_id_set,
                weights_override=weights_override,
            )

            filtered_matches = [
                m
                for m in raw_matches
                if min_score is None or m.total_score >= min_score
            ]
            serialized_items = tuple(
                self._serialize_match_item(
                    match=item,
                    rank=idx,
                    repo=repo,
                    include_profile_summary=include_profile_summary,
                )
                for idx, item in enumerate(filtered_matches, start=1)
            )

        now_iso = _utc_now_iso()
        outcome = ScopedMatchOutcome(
            internship_batch_id=scope.internship_batch_id,
            position_id=scope.position_id,
            jd_id=jd.jd_id,
            total_candidates_in_scope=total_candidates,
            returned_count=len(serialized_items),
            matched_at_utc=now_iso,
            use_reranker=use_reranker,
            weights_used=weights_dict,
            results=serialized_items,
        )
        self._workspace.write_latest_match(scope, self._outcome_to_dict(outcome))
        return outcome

    def get_latest_match(
        self,
        *,
        internship_batch_id: str,
        position_id: str,
    ) -> ScopedMatchOutcome:
        scope = self._workspace.validate_scope(internship_batch_id, position_id)
        if not self._workspace.scope_exists(scope):
            raise ScopeNotFoundError(scope.internship_batch_id, scope.position_id)

        snapshot = self._workspace.read_latest_match(scope)
        if snapshot is None:
            raise MatchSnapshotNotFoundError(scope.internship_batch_id, scope.position_id)

        return ScopedMatchOutcome(
            internship_batch_id=str(snapshot["internship_batch_id"]),
            position_id=str(snapshot["position_id"]),
            jd_id=str(snapshot["jd_id"]),
            total_candidates_in_scope=int(snapshot["total_candidates_in_scope"]),
            returned_count=int(snapshot["returned_count"]),
            matched_at_utc=str(snapshot["matched_at_utc"]),
            use_reranker=bool(snapshot.get("use_reranker", False)),
            weights_used=dict(snapshot.get("weights_used") or {}),
            results=tuple(snapshot.get("results") or []),
        )

    def explain_candidate_match(
        self,
        *,
        internship_batch_id: str,
        position_id: str,
        cv_id: str,
        use_reranker: bool = False,
        include_profile_summary: bool = True,
    ) -> dict[str, Any]:
        scope, jd = self._load_scope_and_jd(internship_batch_id, position_id)
        safe_cv_id = self._workspace.validate_cv_id(cv_id)

        with self._index_registry.scope_lock(scope):
            repo = self._index_registry.get_repository(scope)
            if repo.get_by_id(safe_cv_id) is None:
                raise CandidateNotFoundInScopeError(
                    scope.internship_batch_id,
                    scope.position_id,
                    safe_cv_id,
                )
            service = self._build_matching_service(repo)
            matches = service.match(
                jd=jd,
                top_k=1,
                coarse_top_n=1,
                use_reranker=use_reranker,
                candidate_cv_ids={safe_cv_id},
            )
            if not matches:
                raise CandidateNotFoundInScopeError(
                    scope.internship_batch_id,
                    scope.position_id,
                    safe_cv_id,
                )
            return self._serialize_match_item(
                match=matches[0],
                rank=1,
                repo=repo,
                include_profile_summary=include_profile_summary,
            )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_scope_and_jd(
        self,
        internship_batch_id: str,
        position_id: str,
    ) -> tuple[ScopeRef, JobDescription]:
        scope = self._workspace.validate_scope(internship_batch_id, position_id)
        if not self._workspace.scope_exists(scope):
            raise ScopeNotFoundError(scope.internship_batch_id, scope.position_id)

        raw_jd = self._workspace.read_jd(scope)
        if raw_jd is None:
            raise ScopeJDNotFoundError(scope.internship_batch_id, scope.position_id)

        return scope, JobDescription.from_dict(raw_jd)

    def _build_matching_service(self, repo: ICandidateRepository) -> MatchingService:
        return MatchingService(
            candidate_repository=repo,
            encoder_port=self._encoder,
            scorer=self._scorer,
            normalizer=self._normalizer,
            taxonomy_repository=self._taxonomy_repo,
            reranker_port=self._reranker,
        )

    @staticmethod
    def _serialize_match_item(
        *,
        match: MatchResult,
        rank: int,
        repo: ICandidateRepository,
        include_profile_summary: bool,
    ) -> dict[str, Any]:
        payload = match.to_dict()
        payload["rank"] = rank
        if include_profile_summary:
            record = repo.get_by_id(match.cv_id)
            payload["profile_summary"] = record.profile.to_dict() if record is not None else None
        else:
            payload["profile_summary"] = None
        return payload

    @staticmethod
    def _outcome_to_dict(outcome: ScopedMatchOutcome) -> dict[str, Any]:
        return {
            "internship_batch_id": outcome.internship_batch_id,
            "position_id": outcome.position_id,
            "jd_id": outcome.jd_id,
            "total_candidates_in_scope": outcome.total_candidates_in_scope,
            "returned_count": outcome.returned_count,
            "matched_at_utc": outcome.matched_at_utc,
            "use_reranker": outcome.use_reranker,
            "weights_used": outcome.weights_used,
            "results": list(outcome.results),
        }
