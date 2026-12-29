"""系统级路由：健康检查与显存状态（对齐 KamlPro free_api）。"""

from fastapi import APIRouter, Depends

from src.api.schemas import HealthResponse, StandardEnvelope
from src.core.runtime import DEFAULT_STAGES, worker
from src.core.security import verify_token

router = APIRouter(tags=["系统"])


@router.get(
    "/health",
    summary="健康检查",
    response_model=HealthResponse,
    description="检查服务是否在线、当前队列水位以及是否处于 0 显存空闲态。",
)
def health():
    rt = worker.get_runtime_state()
    return {
        "ok": True,
        "service": "verdict-audio",
        "default_stages": DEFAULT_STAGES,
        "vram_idle": rt["vram_idle"],
        "active_task_id": rt["active_task_id"],
        "queue_size": rt["queue_size"],
    }


@router.post(
    "/free",
    summary="显存状态确认 / 空闲释放（兼容 KamlPro free_api）",
    response_model=StandardEnvelope,
    description=(
        "对齐 `KamlPro` 的 `free_api` 调度契约。由于本服务采用**子进程跑完即退出**架构，"
        "空闲时本身恒定占用 0 显存，本接口立即返回当前显存空闲状态；不会误杀正在执行的任务。"
        "如需强行中止活跃任务释放显存，请调用 `POST /cancel/{task_id}`。"
    ),
)
def free_memory(_token=Depends(verify_token)):
    rt = worker.get_runtime_state()
    msg = (
        "当前空闲，显存已归零"
        if rt["vram_idle"]
        else f"任务 {rt['active_task_id']} 执行中，完成后自动退出子进程归还显存"
    )
    return {"status": "success", "code": 0, "message": msg, "data": rt}
