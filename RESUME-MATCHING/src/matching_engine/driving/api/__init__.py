"""Future FastAPI Driving Adapter package (Phase 2 extension point).

When exposing HTTP endpoints later, initialize `AppContainer` once inside FastAPI's
`lifespan` context manager via `matching_engine.container.build_container()` and
inject `container.indexing_service` / `container.matching_service` into controllers.
"""
