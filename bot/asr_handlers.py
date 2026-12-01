"""Роутер: голосовые, аудио и видео -> расшифровка. Подключается в main.py, только если ASR включён и модель есть."""
import asyncio, html, logging, math, os, tempfile
from aiogram import F, Router
from aiogram.types import Message

from .asr import AsrError, Recognizer
from .storage import Storage
from .texts import ASR_BUSY, ASR_TOO_LONG, AUTOMATIC_TRANSCRIPT

log = logging.getLogger("keleni.asr")


async def probe_duration(path: str) -> float | None:
    """Telegram не сообщает длительность файлов, присланных документом."""
    try:
        proc = await asyncio.create_subprocess_exec(
            "ffprobe", "-v", "error", "-protocol_whitelist", "file,pipe",
            "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", path,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
        )
    except OSError:
        return None
    try:
        output, _ = await asyncio.wait_for(proc.communicate(), 5)
        seconds = float(output)
        return seconds if proc.returncode == 0 and math.isfinite(seconds) and seconds > 0 else None
    except asyncio.TimeoutError:
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
        await proc.wait()
    except ValueError:
        pass
    return None


def build_asr_router(rec: Recognizer, admins: set, storage: Storage) -> Router:
    r = Router()
    MEDIA = F.voice | F.audio | F.video | F.video_note | (F.document & F.document.mime_type.regexp(r"^(audio|video)/"))

    @r.message(MEDIA)
    async def on_media(m: Message):
        f = m.voice or m.audio or m.video or m.video_note or m.document
        uid = m.from_user.id
        admin = uid in admins
        if f.file_size and f.file_size > rec.max_bytes:
            await m.answer(f"Файл больше {rec.max_bytes // 2**20} МБ. Пришлите файл меньшего размера.")
            return
        dur = getattr(f, "duration", None)
        if dur and dur > rec.max_sec:
            await m.answer(ASR_TOO_LONG.format(seconds=rec.max_sec))
            return
        if not rec.try_reserve():
            await m.answer(ASR_BUSY)
            return
        if not admin:
            deny = rec.limits.check(uid)
            if deny:
                rec.release_reservation()
                await m.answer(deny)
                return
        done = False
        reserved = True
        try:
            await m.answer("Запись принята. Пришлю расшифровку.")
            with tempfile.TemporaryDirectory() as td:
                path = os.path.join(td, "in")
                await m.bot.download(f, destination=path)
                if not dur:
                    dur = await probe_duration(path)
                    if dur and dur > rec.max_sec:
                        raise AsrError(ASR_TOO_LONG.format(seconds=rec.max_sec))

                punctuation = bool(storage.settings(uid)["asr_punctuation"])
                reserved = False  # transcribe_file освобождает слот в своём finally
                texts, _ = await rec.transcribe_file(
                    path, reserved=True, punctuation=punctuation,
                )
            done = True
        except AsrError as e:
            await m.answer(html.escape(str(e)))
            return
        except Exception:
            log.exception("ошибка распознавания")
            await m.answer("Расшифровка не получилась. Попробуйте ещё раз чуть позже.")
            return
        finally:
            if reserved:
                rec.release_reservation()
            if not done and not admin:
                rec.limits.refund(uid)
        if not texts:
            await m.answer("Не разобрал речь. Попробуйте прислать запись, где голос слышно лучше.")
            return
        body = "\n".join(texts)
        while len(body) > 3900:
            end = body.rfind("\n", 1, 3901)
            if end < 0:
                end = body.rfind(" ", 1, 3901)
            if end < 0:
                end = 3900
            await m.answer(html.escape(body[:end]))
            body = body[end:].lstrip()
        await m.answer(f"{html.escape(body)}\n\n<i>{AUTOMATIC_TRANSCRIPT}</i>")

    return r
