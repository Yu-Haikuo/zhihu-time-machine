from hashlib import sha256
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import StringConstraints

from .judgment import JudgmentError, classify_question, judge_trial
from .models import TrialCard, TrialRequest, TrialResponse
from .zhihu import ZhihuError, search

app = FastAPI(title="知识时光机")
FRONTEND = Path(__file__).resolve().parent.parent / "frontend" / "knowledge-time-machine.html"
SHARES = FRONTEND.parents[1] / ".shared-cards"


@app.post("/api/shares")
def share(card: TrialCard) -> dict[str, str]:
    content = card.model_dump_json().encode()
    key = sha256(content).hexdigest()[:24]
    SHARES.mkdir(exist_ok=True)
    path = SHARES / f"{key}.json"
    if not path.exists():
        path.write_bytes(content)
    return {"id": key}


@app.get("/api/shares/{key}")
def shared_card(key: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{24}$")]) -> TrialCard:
    path = SHARES / f"{key}.json"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="找不到这张分享卡片。")
    return TrialCard.model_validate_json(path.read_bytes())


@app.get("/", response_class=FileResponse)
def index() -> FileResponse:
    return FileResponse(FRONTEND, media_type="text/html")


@app.post("/api/trial")
async def trial(request: TrialRequest) -> TrialResponse:
    question = request.question
    try:
        queries = await classify_question(question)
        if queries is None:
            return TrialResponse(
                status="unsupported",
                message="目前试用版仅支持能用「是／否」回答的问题。",
            )
        candidates, hot_titles = await search(queries)
        return await judge_trial(question, candidates, hot_titles)
    except (ZhihuError, JudgmentError) as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
