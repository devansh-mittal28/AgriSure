from __future__ import annotations


from fastapi import FastAPI, HTTPException

from fastapi.middleware.cors import CORSMiddleware

from pydantic import BaseModel, Field

from backend.scripts.predict import predict_from_inputs

app = FastAPI(title="AgriSure MVP API", version="0.1.0")


app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "https://agrisurev1.vercel.app"],
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):

    zip_code: str = Field(..., examples=["53703"])

    crop_type: str = Field(..., examples=["corn", "soybean", "wheat"])

    acreage: float = Field(..., gt=0, examples=[120])

    target_season: str = Field(..., examples=["Spring 2026"])


@app.get("/health")
def health():

    return {"status": "ok"}


@app.post("/predict")
def predict(req: PredictRequest):

    try:

        payload = predict_from_inputs(
            zip_code=req.zip_code,
            crop_type=req.crop_type,
            acreage=req.acreage,
            target_season=req.target_season,
        )

        return payload

    except ValueError as e:

        raise HTTPException(status_code=400, detail=str(e))

    except FileNotFoundError as e:

        raise HTTPException(status_code=500, detail=str(e))

    except Exception as e:

        raise HTTPException(status_code=500, detail=f"Unexpected error: {e}")
