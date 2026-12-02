# -*- coding: utf-8 -*-
"""
component/data/reward_input.py

Data model definitions for Reward processor input parameters.
Corresponds to the RewardInput structure in protocol.py.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field

from ...common.model_types import (
    FunctionType as FuncType,
)
from .base_data_model import (
    BaseDataModel,
    AgentOutput,
    RequestMetadata,
)


# ========================================================================== #
#                              INPUT: REWARD REQUEST                         #
# ========================================================================== #


class Trajectory(BaseModel):
    """Conversation history for one trajectory in a session."""

    trajectory_id: Optional[int]
    prompt: Optional[List[Dict[str, Any]]]
    completions: List[Dict[str, Any]]


class RewardInput(BaseDataModel):
    """
    Input parameter model for Reward business processor.

    Corresponds to the RewardInput structure in protocol.py.
    """

    func_type: FuncType = FuncType.REWARD

    ground_truth: Optional[Any] = Field(
        default=None,
        description="The expected gold-standard answer used for reward "
        "calculation or automated evaluation.",
    )

    request_metadata: Optional[RequestMetadata] = Field(
        default=None,
        description="The metadata for the request.",
    )

    agent_output: AgentOutput = Field(
        ...,
        description="The agent output for the reward calculation.",
    )

    trajectories: Optional[List[Trajectory]] = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="Trajectories captured for this session.",
    )

    model_config = ConfigDict(extra="allow")
