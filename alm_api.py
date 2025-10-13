import asyncio
import time

from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.sampling_params import SamplingParams

async def demo_alm_api():
    engine_args = AsyncEngineArgs(
        model="gpt2",
        enforce_eager=True,
        max_model_len=256,
        gpu_memory_utilization=0.7,
    )
    sampling_params = SamplingParams(
        temperature=0.8,
        max_tokens=50,
    )
    llm = AsyncLLM.from_engine_args(engine_args)
    req_id = "test"

    q_fut = asyncio.Future()

    async def producer():
        print(f"[producer {time.time()}] starting")
        total_in = 0
        q = None
        for i in range(5):
            total_in += 1
            if i == 0:
                q = llm.generate("who are you? please repeat again and again.", sampling_params, request_id=req_id, is_streaming=True)
                q_fut.set_result(q)
            else:
                await llm.append("hi", request_id=req_id, sampling_params=sampling_params)
            print(f"[producer {time.time()}] total_in: {total_in}")
            await asyncio.sleep(1)
        return total_in

    async def consumer():
        print(f"[consumer {time.time()}] starting")
        q = await q_fut
        total_out = 0
        async for o in q:
            total_out += 1
            print(f"[consumer {time.time()}] out: {o}")
            print(f"[consumer {time.time()}] total_out: {total_out}")
        print(f"[consumer {time.time()}] ending")
        return total_out

    prod_task = asyncio.create_task(producer())
    cons_task = asyncio.create_task(consumer())
    await asyncio.gather(prod_task, cons_task)

if __name__ == "__main__":
    asyncio.run(demo_alm_api())
