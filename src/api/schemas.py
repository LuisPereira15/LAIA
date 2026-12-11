"""Request and response models for flight classification and feedback."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

DelayCategory = Literal['on_time', 'moderate_delay', 'severe_delay']


class FlightInstance(BaseModel):
    """A flight from the leaderboard with the original BTS field names.

    Fields can contain any value and default to `None` when omitted.
    The API cleans values before prediction and keeps extra fields for monitoring.
    """

    model_config = ConfigDict(extra='allow')

    FL_DATE: Any = None
    OP_CARRIER_AIRLINE_ID: Any = None
    ORIGIN: Any = None
    ORIGIN_STATE_ABR: Any = None
    DEST: Any = None
    DEST_STATE_ABR: Any = None
    CRS_DEP_TIME: Any = None
    CRS_ARR_TIME: Any = None
    DISTANCE: Any = None


class ClassifyRequest(BaseModel):
    """A classification request with a required `instances` list that can be empty."""

    model_config = ConfigDict(extra='allow')

    request_id: str | None = None
    mode: str | None = None
    instances: list[FlightInstance]


class ClassifyResponse(BaseModel):
    """One delay category per input flight, in the same order as the request."""

    classifications: list[DelayCategory]


class LabelsRequest(BaseModel):
    """Observed outcomes sent by the leaderboard after prediction.

    `labels` can be a list or null. `outcomes` can have any shape.
    """

    model_config = ConfigDict(extra='allow')

    request_id: str | None = None
    mode: str | None = None
    labels: list[Any] | None = None
    outcomes: Any = None
