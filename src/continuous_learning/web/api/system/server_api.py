"""Route that stops the server cleanly: ``POST /api/server/stop`` (used by the ``stop`` command).

The local-only guard (``web/guard.py``) runs before it, as before every route: only a request to
``127.0.0.1`` or ``localhost`` on the port of the server passes, and a page of another site cannot send it.
The server is asked to exit as with Ctrl+C: the running job goes back to the queue and the workspace is
released by the lifespan. The command line puts the uvicorn server in ``app.state.server``; an app run
without it (inside a command or a test) has nothing to stop and says so.
"""

from fastapi import APIRouter, Request, status
from pydantic import BaseModel

router = APIRouter(prefix="/api/server")


class StopOut(BaseModel):
    """Answer of ``POST /api/server/stop``: whether the server was asked to exit."""

    stopping: bool


@router.post("/stop", status_code=status.HTTP_202_ACCEPTED)
def stop_server(request: Request) -> StopOut:
    """Ask the server to exit once this answer is sent.

    Args:
        request: the request; its app holds the uvicorn server when the command line runs it.

    Returns:
        ``stopping`` true when the server was asked to exit, false when this app runs without one.
    """
    server = getattr(request.app.state, "server", None)
    if server is None:
        return StopOut(stopping=False)
    server.should_exit = True
    return StopOut(stopping=True)
