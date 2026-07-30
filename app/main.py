from dotenv import load_dotenv
load_dotenv(override=True)  # env vars loaded FIRST, before any service imports

from fastapi import FastAPI, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from typing import List

from app import models, schemas, crud
from app.db import engine, get_db
from app.api.receipt import router as receipt_router
from app.api.voice_to_text import router as voice_router
from app.api.assistant_router import router as assistant_router
from app.api.category_router import router as category_router  # <-- NEW
from app.api import recommendation_router  

app = FastAPI(title="Receipt OCR API", version="1.0.0")


@app.on_event("startup")
async def startup():
    async with engine.begin() as conn:
        await conn.run_sync(models.Base.metadata.create_all)


@app.post("/products", response_model=schemas.Product)
async def create_product(product: schemas.ProductCreate, db: AsyncSession = Depends(get_db)):
    return await crud.create_prodcut(db=db, product=product)


@app.get("/products/", response_model=List[schemas.Product])
async def read_product(skip: int = 0, limit: int = 10, db: AsyncSession = Depends(get_db)):
    products = await crud.get_products(db, skip=skip, limit=limit)
    return products


app.include_router(receipt_router, prefix="/api/v1")
app.include_router(voice_router, prefix="/api/v1")
app.include_router(category_router, prefix="/api/v1")   # <-- NEW
app.include_router(assistant_router, prefix="/api/v1")
# app.include_router(ai_router.router, prefix="/api")
app.include_router(recommendation_router.router, prefix="/api") 
