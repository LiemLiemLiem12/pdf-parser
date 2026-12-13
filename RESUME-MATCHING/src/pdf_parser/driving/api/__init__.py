"""HTTP DTO schemas and error mapper for pdf_parser Driving Adapter."""

from pdf_parser.driving.api.error_mapper import map_cv_parser_error
from pdf_parser.driving.api.schemas import (
    CVBatchFailedItemDTO,
    CVMetadataDTO,
    CVProfileDTO,
)

__all__ = [
    "CVBatchFailedItemDTO",
    "CVMetadataDTO",
    "CVProfileDTO",
    "map_cv_parser_error",
]
