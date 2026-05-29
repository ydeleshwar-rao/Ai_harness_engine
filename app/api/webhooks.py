# app/api/webhooks.py
# ─────────────────────────────────────────────────────────────────────────────
# Webhook endpoint — any external service can trigger an AI flow via token.
#
# POST /webhooks/{token}
#
# The token is the flow's webhook_token generated at creation.
# No auth header needed — the token IS the credential.

from fastapi import APIRouter, HTTPException

from app.models.schemas import ExecuteRequest
from app.storage        import flow_store
from app.api.execute    import run_flow

router = APIRouter(prefix="/webhooks", tags=["Webhooks"])


@router.post("/{token}")
async def webhook_trigger(token: str, body: ExecuteRequest):
    """Trigger an AI flow via its webhook token."""
    flow = flow_store.get_flow_by_webhook_token(token)
    if not flow:
        raise HTTPException(status_code=404, detail="Invalid or inactive webhook token")

    return await run_flow(flow, body, user_id=flow["user_id"])
