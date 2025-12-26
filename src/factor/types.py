from typing import Optional, Any, Union, List
from pydantic import BaseModel, Field, ConfigDict

class Factor(BaseModel):
    """Base class for all factors."""
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")
    
    type: str = Field(description="The type of the factor")
    expression: str = Field(description="The expression of the factor")
    description: str = Field(description="The description of the factor")
    names: List[str] = Field(description="The returned names of the factors")
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    
    def __call__(self, **kwargs) -> Any:
        """Call the factor with the given arguments."""
        raise NotImplementedError("Subclasses should implement this method.")