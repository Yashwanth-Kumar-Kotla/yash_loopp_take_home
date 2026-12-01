"""Voice tokens: a short-lived LiveKit token for the session's room, with the agent dispatched into it."""

import json
import uuid
from datetime import timedelta

from fastapi import APIRouter, Depends, HTTPException, Request
from livekit import api
from pydantic import BaseModel

from core.orchestrator.run import Deps
from services.api import deps as d

VOICE_TOKEN_TTL = timedelta(seconds=300)  # spec: max 5 voice minutes per token

router = APIRouter(prefix="/voice", tags=["voice"])


class VoiceTokenRequest(BaseModel):
    session_id: uuid.UUID


class VoiceTokenResponse(BaseModel):
    token: str
    url: str
    room: str


def room_name(session_id: uuid.UUID | str) -> str:
    return f"sess_{session_id}"


@router.post("/token")
async def voice_token(
    req: VoiceTokenRequest, request: Request, deps: Deps = Depends(d.deps)
) -> VoiceTokenResponse:
    s = d.settings(request)
    if not (s.livekit_url and s.livekit_api_key and s.livekit_api_secret):
        raise HTTPException(status_code=503, detail="voice_not_configured")
    sid = str(req.session_id)
    await d.require_session(deps, sid)
    d.enforce(d.limits(request).voice_session, sid)  # 3 tokens / 10 min; each token lives 5 min
    room = room_name(sid)
    token = (
        api.AccessToken(s.livekit_api_key, s.livekit_api_secret)
        .with_identity(f"user_{sid[:8]}_{uuid.uuid4().hex[:6]}")
        .with_name("Customer")
        .with_ttl(VOICE_TOKEN_TTL)
        .with_grants(
            api.VideoGrants(
                room_join=True, room=room, can_publish=True, can_subscribe=True, can_publish_data=True
            )
        )
        .with_room_config(
            api.RoomConfiguration(
                agents=[
                    api.RoomAgentDispatch(
                        agent_name=s.voice_agent_name, metadata=json.dumps({"session_id": sid})
                    )
                ]
            )
        )
        .to_jwt()
    )
    return VoiceTokenResponse(token=token, url=s.livekit_url, room=room)
