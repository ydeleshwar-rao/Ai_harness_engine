# app/api/flows.py
# ─────────────────────────────────────────────────────────────────────────────
# CRUD for user-defined AI flows.
#
# POST   /flows          — create a new flow
# GET    /flows          — list all flows for the current user
# GET    /flows/{id}     — get a single flow
# PATCH  /flows/{id}     — update a flow
# DELETE /flows/{id}     — delete a flow
# GET    /flows/{id}/executions — execution history + cost log

from fastapi import APIRouter, HTTPException, Request

from app.models.schemas  import FlowCreateRequest, FlowUpdateRequest, FlowResponse
from app.storage         import flow_store

router = APIRouter(prefix="/flows", tags=["Flows"])


def _uid(request: Request) -> str:
    return getattr(request.state, "user_id", "anonymous")


@router.post("", response_model=FlowResponse, status_code=201)
def create_flow(body: FlowCreateRequest, request: Request):
    """Create and save a new AI flow. Returns the flow with its webhook_token."""
    try:
        flow = flow_store.create_flow(_uid(request), body.model_dump())
        return flow
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("", response_model=list[dict])
def list_flows(request: Request):
    """List all flows belonging to the current user."""
    return flow_store.list_flows(_uid(request))


@router.get("/{flow_id}", response_model=FlowResponse)
def get_flow(flow_id: str, request: Request):
    flow = flow_store.get_flow(flow_id, _uid(request))
    if not flow:
        raise HTTPException(status_code=404, detail="Flow not found")
    return flow


@router.patch("/{flow_id}", response_model=FlowResponse)
def update_flow(flow_id: str, body: FlowUpdateRequest, request: Request):
    flow = flow_store.update_flow(flow_id, _uid(request), body.model_dump(exclude_none=True))
    if not flow:
        raise HTTPException(status_code=404, detail="Flow not found")
    return flow


@router.delete("/{flow_id}", status_code=204)
def delete_flow(flow_id: str, request: Request):
    flow_store.delete_flow(flow_id, _uid(request))


@router.get("/{flow_id}/executions")
def get_executions(flow_id: str, request: Request, limit: int = 50):
    """Execution history for a flow — includes tokens, cost, duration, cache hits."""
    return flow_store.get_executions(flow_id, _uid(request), limit)
