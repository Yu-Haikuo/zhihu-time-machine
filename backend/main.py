from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from .judgment import JudgmentError, classify_question, judge_trial
from .models import TrialRequest, TrialResponse
from .zhihu import ZhihuError, search

app = FastAPI(title="知识时光机")
FRONTEND = Path(__file__).resolve().parent.parent / "frontend" / "knowledge-time-machine.html"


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
