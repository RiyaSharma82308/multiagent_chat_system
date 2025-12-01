# orchestration/state.py
from pydantic import BaseModel
from typing import Optional

class AppState(BaseModel):
    user_query: str = ""
    query_type: Optional[str] = None
    customer_id: Optional[str] = None
    area_text: Optional[str] = None
    response: Optional[str] = None
