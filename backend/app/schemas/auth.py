import uuid
from datetime import datetime
from pydantic import BaseModel, ConfigDict, field_validator


class UserCreate(BaseModel):
    full_name: str | None = None
    email: str | None = None
    phone: str | None = None
    password: str
    role: str = "mother"
    # Admin accounts cannot be created through public registration. CHW and
    # clinician are still self-selectable here for the pilot; before a real
    # deployment they should be gated too (invite or staff-provisioning flow).

    @field_validator("role")
    @classmethod
    def role_allowed_at_registration(cls, v: str) -> str:
        if v not in ("mother", "chw", "clinician"):
            raise ValueError("role must be mother, chw or clinician")
        return v


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    full_name: str | None
    email: str | None
    phone: str | None
    role: str
    created_at: datetime


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"


class ForgotPasswordRequest(BaseModel):
    email: str | None = None
    phone: str | None = None


class ResetPasswordRequest(BaseModel):
    token: str
    new_password: str
