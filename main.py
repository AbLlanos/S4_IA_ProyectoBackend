from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
import base64, os, asyncio
from services.assistant_service import (
    process_image, format_order, speech_to_text,
    get_history, reset_history, client, instructions_agent1, VECTOR_STORE_ID
)

from openai.types.responses import ResponseTextDeltaEvent

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/chat/text")
async def chat_text_stream(
    message: str = Form(...),
    session_id: str = Form(default="default")
):
    try:
        history = get_history(session_id)
        history.append({"role": "user", "content": message})

        import queue
        import threading

        q: queue.Queue = queue.Queue()

        def run_openai():
            try:
                stream = client.responses.create(
                    model="gpt-4o-mini",
                    instructions=instructions_agent1,
                    input=history,
                    tools=[{"type": "file_search", "vector_store_ids": [VECTOR_STORE_ID]}],
                    stream=True
                )
                full = ""
                for event in stream:
                    if isinstance(event, ResponseTextDeltaEvent):
                        full += event.delta
                        q.put(event.delta)
                history.append({"role": "assistant", "content": full})
            finally:
                q.put(None)  # señal de fin

        threading.Thread(target=run_openai, daemon=True).start()

        async def generate():
            while True:
                try:
                    chunk = q.get(timeout=30)
                except queue.Empty:
                    break
                if chunk is None:
                    break
                yield chunk.encode("utf-8")
                await asyncio.sleep(0)  # fuerza flush

        return StreamingResponse(
            generate(),
            media_type="text/plain; charset=utf-8",
            headers={
                "X-Accel-Buffering": "no",
                "Cache-Control": "no-cache, no-transform",
                "Connection": "keep-alive"
            }
        )

    except Exception as e:
        print("Error en /chat/text:", e)
        raise HTTPException(status_code=500, detail=str(e))



@app.post("/chat/image")
async def chat_image(
    file: UploadFile = File(...),
    instruction: str = Form(default=""),
    session_id: str = Form(default="default")
):
    try:
        image_bytes = await file.read()
        base64_image = base64.b64encode(image_bytes).decode("utf-8")
        response = process_image(base64_image, instruction, session_id)
        return {"response": response}
    except Exception as e:
        print("Error en /chat/image:", e)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat/confirm")
async def confirm_order(
    last_response: str = Form(...),
    session_id: str = Form(default="default")   
):
    try:
        formatted = format_order(last_response)
        reset_history(session_id)               
        return {"status": "confirmed", "pedido": formatted.dict()}
    except Exception as e:
        print("Error en /chat/confirm:", e)
        raise HTTPException(status_code=500, detail=str(e))


#Revisar
@app.post("/chat/audio")
async def chat_audio(
    file: UploadFile = File(...),
    session_id: str = Form(default="default")
):
    try:
        audio_bytes = await file.read()
        temp_path = f"temp_audio_{session_id}.webm"
        with open(temp_path, "wb") as f:
            f.write(audio_bytes)
        with open(temp_path, "rb") as f:
            transcription = speech_to_text(f)
        os.remove(temp_path)

        history = get_history(session_id)
        history.append({"role": "user", "content": transcription})

        full_response = ""
        stream = client.responses.create(
            model="gpt-4o-mini",
            instructions=instructions_agent1,
            input=history,
            tools=[{"type": "file_search", "vector_store_ids": [VECTOR_STORE_ID]}],
            stream=True
        )
        for event in stream:
            if isinstance(event, ResponseTextDeltaEvent):
                full_response += event.delta

        history.append({"role": "assistant", "content": full_response})
        return {"response": full_response, "transcription": transcription}

    except Exception as e:
        print("Error en /chat/audio:", e)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/")
async def root():
    return {"status": "ok", "message": "FastAPI está corriendo"}
