"""Прогон бота без сети: подменённая сессия aiogram записывает все запросы.

    python tests/smoke.py
"""
import asyncio
from dataclasses import replace
import html
import re
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.client.session.base import BaseSession
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.methods import (AnswerCallbackQuery, EditMessageReplyMarkup, EditMessageText, GetFile,
                             SendChatAction, SendMessage, SendVoice)
from aiogram.types import File, Message, Update

from bot import texts
from bot.asr import Recognizer
from bot.asr_handlers import build_asr_router
from bot.corpus import Corpus
from bot.handlers import build_router, main_menu
from bot.practice import dictation_score
from bot.storage import Storage

CHAT = {"id": 42, "type": "private"}
USER = {"id": 42, "is_bot": False, "first_name": "T"}


class FakeSession(BaseSession):
    def __init__(self):
        super().__init__()
        self.calls = []
        self.mid = 100

    async def make_request(self, bot, method, timeout=None):
        self.calls.append(method)
        if isinstance(method, (AnswerCallbackQuery, SendChatAction)):
            return True
        if isinstance(method, GetFile):
            return File(file_id=method.file_id, file_unique_id="U", file_path="voice.ogg")
        if isinstance(method, (SendMessage, SendVoice, EditMessageText, EditMessageReplyMarkup)):
            self.mid += 1
            msg = {"message_id": self.mid, "date": int(time.time()), "chat": CHAT,
                   "text": getattr(method, "text", None) or "x"}
            if isinstance(method, SendVoice):
                msg["voice"] = {"file_id": f"F{self.mid}", "file_unique_id": f"U{self.mid}",
                                "duration": 1}
            return Message.model_validate(msg, context={"bot": bot})
        return True

    async def stream_content(self, *a, **k):
        yield b""

    async def close(self):
        pass


async def main():
    corpus = Corpus()
    if not any(s.transcript_kind == "automatic" and 12 <= s.duration <= 28 and t.clip(s.n)
               for t in corpus.texts.values() for s in t.sentences):
        recording, clip = next(
            (t, s) for t in corpus.texts.values() for s in t.sentences
            if t.id not in {"SFS_2008_Witch_flk", "LZB_2018_Bio_nar", "SGC_2007_Kalmyk_nar"}
            and 12 <= s.duration <= 28 and t.clip(s.n))
        recording.sentences[clip.n - 1] = replace(
            clip, cyr="Черновик для проверки", lat="", ru="", en="", transcript_kind="automatic")
    tmp = Path(tempfile.mkdtemp())
    db = tmp / "db.sqlite"
    with sqlite3.connect(db) as legacy:
        legacy.execute("CREATE TABLE users (user_id INTEGER PRIMARY KEY, script TEXT, lang TEXT, "
                       "spoiler INTEGER, first_seen REAL, last_seen REAL)")
        legacy.execute("INSERT INTO users VALUES (42, 'cyr', 'ru', 1, 0, 0)")
    storage = Storage(db)
    assert storage.settings(42) == {"script": "cyr", "lang": "ru", "spoiler": 1, "asr_punctuation": 0}
    session = FakeSession()
    bot = Bot("1:TEST", session=session, default=DefaultBotProperties(parse_mode="HTML"))
    dp = Dispatcher(storage=MemoryStorage())
    class FakeRecognizer(Recognizer):
        def _run(self, src, punctuation=None):
            return (["Кен ирв?"] if punctuation else ["кен ирв"]), 1.0

    rec = FakeRecognizer(tmp)
    dp.include_router(build_asr_router(rec, {42, 43}, storage))
    dp.include_router(build_router(corpus, storage, {42}, tmp, asr_available=True))
    uid = [0]

    def upd(**kw):
        uid[0] += 1
        return Update.model_validate({"update_id": uid[0], **kw}, context={"bot": bot})

    async def text(t, user=USER):
        session.calls.clear()
        await dp.feed_update(bot, upd(message={"message_id": uid[0], "date": int(time.time()),
                                                "chat": CHAT, "from": user, "text": t}))
        return list(session.calls)

    async def click(data, user=USER):
        session.calls.clear()
        await dp.feed_update(bot, upd(callback_query={
            "id": str(uid[0]), "from": user, "chat_instance": "c", "data": data,
            "message": {"message_id": 1, "date": int(time.time()), "chat": CHAT, "text": "x"}}))
        return list(session.calls)

    async def voice(user):
        session.calls.clear()
        await dp.feed_update(bot, upd(message={
            "message_id": uid[0], "date": int(time.time()), "chat": CHAT, "from": user,
            "voice": {"file_id": "audio", "file_unique_id": "U", "duration": 1},
        }))
        messages = [call.text for call in session.calls if isinstance(call, SendMessage)]
        assert len(messages) == 2
        assert messages[0] == "Запись принята. Пришлю расшифровку."
        assert not any(isinstance(call, EditMessageText) for call in session.calls)
        return messages[-1]

    def show(calls, label):
        out = [c for c in calls if isinstance(c, (SendMessage, SendVoice, EditMessageText))]
        assert out, f"{label}: бот ничего не ответил ({[type(c).__name__ for c in calls]})"
        for c in out:
            body = getattr(c, "text", None) or getattr(c, "caption", "") or ""
            kbd = getattr(c, "reply_markup", None)
            btns = []
            if kbd is not None and hasattr(kbd, "inline_keyboard"):
                btns = [b.callback_data for row in kbd.inline_keyboard for b in row]
                for d in btns:
                    assert len(d.encode()) <= 64, d
            excerpt = re.sub(r"\s+", " ", body)[:150]
            print(f"[{label}] {type(c).__name__}: {excerpt!r} {btns[:8]}")
        return out

    start = show(await text("/start"), "start")[0]
    assert start.text == texts.START

    def labels(markup):
        return [[button.text for button in row] for row in markup.keyboard]

    home = [["Слушать", "Распознать речь"], ["Упражнения", "Поиск"], ["Разметить аудио"]]
    assert labels(start.reply_markup) == home
    assert labels(main_menu(False)) == [["Слушать"], ["Упражнения", "Поиск"], ["Разметить аудио"]]
    listen = show(await text("Слушать"), "listen menu")[0]
    assert labels(listen.reply_markup) == [
        ["Все записи", "Случайная запись"], ["Случайная фраза"], ["В главное меню"],
    ]
    show(await text("Все записи"), "catalog")
    cambridge = next(t for t in corpus.by_genre("recordings_kalmyk")
                     if t.title_ru == "Pavel Antonov, About My Clan")
    archive_index = corpus.index[cambridge.id]
    card = show(await click(f"t:{archive_index}"), "Cambridge card")[0]
    assert cambridge.source_url in card.text and "Оригинал в архиве Cambridge" in card.text
    assert "CC BY-NC-ND" in card.text
    title, details, description, source = card.text.split("\n\n")
    assert title == "<b>Pavel Antonov, About My Clan</b>"
    assert details.startswith("<i>Калмыцкие записи · ")
    assert description.startswith("<b>Описание</b>\nPavel relays a legend")
    assert source.startswith("<b>Источник</b>\nTerbish, Baasanjav")
    card_buttons = {button.text: button.callback_data for row in card.reply_markup.inline_keyboard
                    for button in row}
    full = show(await click(f"f:{archive_index}"), "Cambridge audio")[0]
    assert isinstance(full, SendVoice) and cambridge.source_url in full.caption
    assert "\n\n<b>Описание</b>\n" in full.caption and "\n\n<b>Источник</b>\n" in full.caption
    draft = cambridge.sentences[0]
    excerpt = show(await click(f"s:{archive_index}:{draft.n}"), "Cambridge excerpt")[0]
    assert isinstance(excerpt, SendVoice) and cambridge.source_url in excerpt.caption
    assert draft.cyr not in excerpt.caption
    transcript = show(await click(card_buttons["Расшифровка"]), "Cambridge transcript")[0]
    assert "Фрагмент 1/11" in transcript.text and texts.AUTOMATIC_TRANSCRIPT in transcript.text
    assert html.escape(draft.cyr) in transcript.text
    transcript_buttons = {button.text: button.callback_data
                          for row in transcript.reply_markup.inline_keyboard for button in row}
    assert transcript_buttons["Слушать фрагмент"] == f"s:{archive_index}:1"
    second = show(await click(transcript_buttons["Следующий ▶"]), "Cambridge transcript next")[0]
    assert isinstance(second, EditMessageText) and "Фрагмент 2/11" in second.text
    assert html.escape(cambridge.sentences[1].cyr) in second.text
    recording = corpus.by_genre("recordings_xinjiang")[0]
    xinjiang = show(await click(f"t:{corpus.index[recording.id]}"), "Xinjiang card")[0]
    assert all(button.text != "Расшифровка" for row in xinjiang.reply_markup.inline_keyboard for button in row)
    back = show(await text("В главное меню"), "back to main")[0]
    assert labels(back.reply_markup) == home
    recognition = show(await text("Распознать речь"), "recognition prompt")[0]
    assert recognition.text == texts.ASR_PROMPT
    assert (await voice(USER)).startswith("кен ирв")
    exercises = show(await text("Упражнения"), "exercises menu")[0]
    assert labels(exercises.reply_markup) == [["Диктант", "Угадай перевод"], ["В главное меню"]]
    show(await text("📚 Все записи"), "old keyboard")
    show(await click("g:nar:0"), "genre")
    show(await click("g:nar:5"), "genre p6")
    i = corpus.index["SFS_2008_Witch_flk"]
    show(await click(f"t:{i}"), "card")
    show(await click(f"f:{i}"), "full")
    show(await click(f"s:{i}:1"), "sent1")
    show(await click(f"s:{i}:1"), "sent1 again")    # теперь по file_id
    show(await click(f"sl:{i}:2"), "slow")
    show(await click(f"x:{i}:0"), "fulltext")
    j = corpus.index["LZB_2018_Bio_nar"]
    pages = show(await click(f"x:{j}:3"), "fulltext long p4")
    assert len(pages[0].text) < 4096
    k = corpus.index["SGC_2007_Kalmyk_nar"]
    show(await click(f"t:{k}"), "card unaligned")
    show(await click(f"s:{k}:1"), "sent unaligned")
    na = corpus.index["DBB_2007_Mother_flk"]
    show(await click(f"t:{na}"), "card no audio")
    random_recording = show(await text("Случайная запись"), "random")
    assert len(random_recording) == 1 and isinstance(random_recording[0], SendVoice)
    card_button = next(b for row in random_recording[0].reply_markup.inline_keyboard for b in row
                       if b.text == "К записи")
    show(await click(card_button.callback_data), "random recording card")
    show(await text("🎧 Случайное предложение"), "rsent")
    for q in ["волк", "мөрн", "морн", "tea", "бяяҗ", "zzzqqq"]:
        show(await text(q), f"search {q}")
    show(await click("sr:1"), "search p2")
    assert "«Поиск»" in show(await text("/search Поиск"), "search for a button label")[0].text
    show(await text("Диктант"), "dictation")
    show(await text("тер нег"), "dictation answer")
    show(await text("✍️ Диктант"), "dictation2")
    show(await text("/skip"), "skip")
    show(await text("✍️ Диктант"), "dictation3")
    show(await text("Поиск"), "menu during dictation")
    assert "«тер»" in show(await text("тер"), "search after menu")[0].text
    q = show(await text("Угадай перевод"), "quiz")
    qa = [b.callback_data for row in q[-1].reply_markup.inline_keyboard for b in row
          if b.callback_data.startswith("qa:")][0]
    show(await click(qa), "quiz answer")
    settings = show(await text("/settings"), "settings")[0]
    assert any(b.callback_data == "set:asr_punctuation:1" for row in settings.reply_markup.inline_keyboard for b in row)
    enabled = show(await click("set:asr_punctuation:1"), "enable punctuation")[0]
    assert any(b.callback_data == "set:asr_punctuation:0" and b.text == "Пунктуация в расшифровке · вкл."
               for row in enabled.reply_markup.inline_keyboard for b in row)
    assert (await voice(USER)).startswith("Кен ирв?")
    assert (await voice({**USER, "id": 43})).startswith("кен ирв")
    assert Storage(db).settings(42)["asr_punctuation"] == 1
    show(await click("set:asr_punctuation:0"), "disable punctuation")
    assert (await voice(USER)).startswith("кен ирв")
    with_default = Storage(db, asr_punctuation_default=True)
    assert with_default.settings(42)["asr_punctuation"] == 0
    assert with_default.settings(43)["asr_punctuation"] == 1
    show(await click("set:script:both"), "set script")
    show(await click("set:lang:en"), "set lang")
    show(await click(f"s:{i}:3"), "sent with both/en")
    show(await click(f"er:{i}:3"), "report")
    show(await text("правильно так"), "report text")
    if any(t.id.startswith("catalog_") for t in corpus.texts.values()):
        assert all(corpus.index[key] == index for key, index in Corpus(additional=None, recordings=None).index.items())
        assert all(corpus.index[key] == index for key, index in Corpus(recordings=None).index.items())
        removed = next(i for i, tid in enumerate(corpus.callback_order) if tid.startswith("catalog_tv_"))
        assert not any(tid.startswith("catalog_tv_") for tid in corpus.texts)
        stale = await click(f"f:{removed}")
        assert [c.text for c in stale if isinstance(c, AnswerCallbackQuery)] == ["Эта запись больше не доступна."]
        assert not any(isinstance(c, SendVoice) for c in stale)
        full = next(t for t in corpus.texts.values() if t.id.startswith("catalog_") and t.full_audio)
        assert show(await click(f"f:{corpus.index[full.id]}"), "additional full recording")
    participant = {**USER, "id": 43}
    exercise = show(await text("Разметить аудио", participant), "annotation")
    assert "\n\n<b>Автоматическая расшифровка</b>\n<code>" in exercise[1].text
    assert len(exercise) == 2 and isinstance(exercise[0], SendVoice) and "<code>" in exercise[1].text
    buttons = {button.text: button.callback_data for row in exercise[1].reply_markup.inline_keyboard
               for button in row}
    token = buttons["Исправить"].rsplit(":", 1)[-1]
    clip_key, draft = storage.annotation_prompt(43, token)
    assert storage.annotation_prompt(42, token) is None
    assert len(draft) > 0
    candidate = next(s for t in corpus.texts.values() for s in t.sentences
                     if s.transcript_kind == "automatic" and s.annotation_key == clip_key)
    clip_action = f"s:{corpus.index[candidate.text_id]}:{candidate.n}"
    caption = show(await click(clip_action), "unreviewed clip")[0].caption
    assert draft not in caption and "Автоматическая расшифровка" not in caption
    assert not any(isinstance(c, SendMessage) for c in await click(buttons["Верно"]))
    show(await click(buttons["Исправить"], participant), "annotation edit")
    correction = "Калмыцкий текст <правка> для проверки"
    show(await text(correction, participant), "annotation correction")
    assert clip_key not in Storage(db).approved_transcripts()
    review = show(await text("/annotate"), "moderator annotation")
    assert "Вариант участника" in review[1].text and "&lt;правка&gt;" in review[1].text
    accept = next(button.callback_data for row in review[1].reply_markup.inline_keyboard for button in row
                  if button.text == "Верно")
    show(await click(accept), "moderator approval")
    assert Storage(db).approved_transcripts()[clip_key] == correction
    caption = show(await click(clip_action), "approved clip")[0].caption
    assert "&lt;правка&gt;" in caption
    assert not any(isinstance(c, SendMessage) for c in await click(accept))
    assert not corpus.search("правка для проверки")
    approved_matches = corpus.search("проверки", approved=Storage(db).approved_transcripts())
    assert any(match.cyr == correction for match in approved_matches)
    page, cambridge_draft = next((p, s) for p, s in enumerate(cambridge.sentences)
                                 if s.annotation_key != clip_key)
    assert storage.annotate(42, cambridge_draft.annotation_key, cambridge_draft,
                            "correct", "Выверенный текст", True)
    approved_page = show(await click(f"x:{archive_index}:{page}"), "Cambridge approved transcript")[0]
    assert "Выверенный текст" in approved_page.text and "Проверено вручную." in approved_page.text
    assert html.escape(cambridge_draft.cyr) not in approved_page.text
    show(await text("/about"), "about")
    show(await text("/stats"), "stats")

    sc, diff = dictation_score("Нег үкртә, тер үкрән сааһад", "нег укртя тер укрән")
    print(sc, diff)
    assert abs(sc - 0.8) < 1e-9
    print("OK")


asyncio.run(main())
