"""Хэндлеры бота.

Колбэки (≤ 64 байт): текст кодируется номером в каталоге (corpus.index),
предложение — номером в тексте.
  g:<genre>:<page>     список текстов жанра
  t:<i>                карточка текста
  f:<i>                запись целиком
  x:<i>:<page>         текст с переводом, постранично
  s:<i>:<n>            предложение
  sl:<i>:<n>           предложение медленно
  d                    новый диктант
  q                    новый тест;  qa:<i>:<n>:<выбор>:<верный>
  sr:<page>            страница результатов поиска
  set:<ключ>:<знач>    настройки
  er:<i>:<n>           сообщить об ошибке в тексте
"""

import asyncio
import html
import logging
from pathlib import Path
from typing import Dict, List, Optional

from aiogram import F, Router
from aiogram.exceptions import TelegramBadRequest
from aiogram.filters import Command, CommandObject, CommandStart, StateFilter
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.types import (CallbackQuery, FSInputFile, InlineKeyboardButton,
                           InlineKeyboardMarkup, KeyboardButton, Message,
                           ReplyKeyboardMarkup)

from . import texts as T
from .annotations import register_annotations
from .corpus import AUDIO, Corpus, Sentence, Text, highlight
from .practice import dictation_score, quiz_options
from .storage import Storage

log = logging.getLogger("keleni.handlers")

PAGE_TEXTS = 8
PAGE_RESULTS = 5
PAGE_CHARS = 3500


class Mode(StatesGroup):
    dictation = State()
    report = State()


def fmt_dur(sec: float) -> str:
    sec = int(round(sec))
    return f"{sec // 60}:{sec % 60:02d}"


def plural(n: int, one: str, few: str, many: str) -> str:
    k = n % 100
    w = many if 11 <= k <= 14 else one if n % 10 == 1 else few if 2 <= n % 10 <= 4 else many
    return f"{n} {w}"


def kb(rows) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text=t, callback_data=d) for t, d in row] for row in rows if row])


def menu_button(label: str):
    return F.text.in_({label, T.LEGACY_BUTTONS[label]})


SECTIONS = {
    T.BTN_LISTEN: (
        "Что послушаем?",
        [[T.BTN_CATALOG, T.BTN_RANDOM], [T.BTN_SENTENCE]],
    ),
    T.BTN_EXERCISES: (
        "Выберите упражнение.",
        [[T.BTN_DICTATION, T.BTN_QUIZ]],
    ),
}
MENU_BUTTONS = {*SECTIONS, T.BTN_RECOGNIZE, T.BTN_ANNOTATE, T.BTN_BACK, *T.LEGACY_BUTTONS, *T.LEGACY_BUTTONS.values()}


def reply_menu(rows: List[List[str]]) -> ReplyKeyboardMarkup:
    return ReplyKeyboardMarkup(resize_keyboard=True, is_persistent=True, keyboard=[
        [KeyboardButton(text=label) for label in row] for row in rows
    ])


def main_menu(asr_available: bool) -> ReplyKeyboardMarkup:
    listen = [T.BTN_LISTEN]
    if asr_available:
        listen.append(T.BTN_RECOGNIZE)
    return reply_menu([listen, [T.BTN_EXERCISES, T.BTN_SEARCH], [T.BTN_ANNOTATE]])


def build_router(corpus: Corpus, storage: Storage, admins: set,
                 cache_dir: Optional[Path] = None, *, asr_available: bool = False) -> Router:
    r = Router()

    @r.message.outer_middleware()
    async def reset_mode(handler, event: Message, data):
        """Кнопка меню или команда (кроме /skip) отменяет диктант и правку."""
        text = event.text or ""
        command = text.split(maxsplit=1)[0].split("@", 1)[0] if text.startswith("/") else ""
        if text in MENU_BUTTONS or (command and command != "/skip"):
            state: FSMContext = data.get("state")
            if state is not None:
                await state.clear()
        return await handler(event, data)
    @r.callback_query.outer_middleware()
    async def check_catalog_link(handler, event: CallbackQuery, data):
        action, _, rest = (event.data or "").partition(":")
        if action in {"t", "f", "x", "xp", "s", "sl", "er", "qa"}:
            slot = rest.partition(":")[0]
            if (not slot.isdecimal() or int(slot) >= len(corpus.callback_order)
                    or corpus.callback_order[int(slot)] not in corpus.texts):
                await event.answer("Эта запись больше не доступна.")
                return None
        return await handler(event, data)

    last_search: Dict[int, tuple] = {}     # user_id -> (query, [Sentence])
    slow_lock = asyncio.Lock()

    # ---------------------------------------------------------------- утилиты
    def idx(t: Text) -> int:
        return corpus.index[t.id]

    def by_idx(i: str) -> Text:
        return corpus.texts[corpus.callback_order[int(i)]]

    def kalmyk(s: Sentence, script: str) -> str:
        cyr, lat = html.escape(s.cyr), html.escape(s.lat or s.cyr)
        if script == "lat":
            return lat
        if script == "both" and s.lat:
            return f"{cyr}\n<code>{lat}</code>"
        return cyr

    def translation(s: Sentence, lang: str) -> str:
        if lang == "both":
            return "\n".join(html.escape(x) for x in (s.ru, s.en) if x)
        return html.escape((s.en if lang == "en" else s.ru) or "")

    def spoil(text: str, on: bool) -> str:
        return f"<tg-spoiler>{text}</tg-spoiler>" if on and text else text

    async def send_audio_file(msg: Message, path: Path, key: str, caption: str,
                              markup=None, duration: Optional[float] = None):
        """Голосовое по file_id, а если его ещё нет — загрузка с диска."""
        if len(caption) > 1000:
            caption = caption[:990] + "…"
        fid = storage.file_id(key)
        args = dict(caption=caption, reply_markup=markup)
        if duration:
            args["duration"] = int(round(duration))
        if fid:
            try:
                return await msg.answer_voice(fid, **args)
            except TelegramBadRequest:
                storage.drop_file_id(key)
        sent = await msg.answer_voice(FSInputFile(path), **args)
        if sent.voice:
            storage.set_file_id(key, sent.voice.file_id)
        return sent

    # ---------------------------------------------------------------- меню
    @r.message(CommandStart())
    async def start(m: Message):
        storage.touch(m.from_user.id)
        storage.log(m.from_user.id, "start")
        await m.answer(T.START, reply_markup=main_menu(asr_available))

    @r.message(F.text == T.BTN_BACK)
    async def back_to_menu(m: Message):
        await m.answer("Главное меню", reply_markup=main_menu(asr_available))

    @r.message(F.text.in_(set(SECTIONS)))
    async def open_section(m: Message):
        prompt, rows = SECTIONS[m.text]
        await m.answer(prompt, reply_markup=reply_menu([*rows, [T.BTN_BACK]]))

    @r.message(F.text == T.BTN_RECOGNIZE)
    async def recognize_prompt(m: Message):
        if asr_available:
            await m.answer(T.ASR_PROMPT)
        else:
            await m.answer("Распознавание речи сейчас недоступно.", reply_markup=main_menu(asr_available))

    @r.message(Command("about"))
    @r.message(menu_button(T.BTN_ABOUT))
    async def about(m: Message):
        inel = [t for t in corpus.texts.values() if not t.genre.startswith(("manual", "recordings_"))]
        manual = [t for t in corpus.texts.values() if t.genre in {"manual", "manual_other"}]
        extra = len(corpus.texts) - len(inel) - len(manual)
        n_sent = sum(len(t.sentences) for t in inel)
        hours = sum(t.duration for t in inel) / 3600
        text = T.ABOUT.format(texts=len(inel), sent=n_sent, hours=f"{hours:.1f}".replace(".", ","))
        if manual:
            text += T.ABOUT_MANUAL.format(texts=len(manual), sent=sum(len(t.sentences) for t in manual))
        if extra:
            text += (f"\n\n<b>Аудиокаталог</b> · {extra} записей. "
                     "В карточках указаны источники записей.")
        await m.answer(text, disable_web_page_preview=True)

    # ---------------------------------------------------------------- каталог
    def catalog_root():
        rows = [[(f"{name} ({n})", f"g:{g}:0")] for g, name, n in corpus.genres()]
        return "Выберите раздел.", kb(rows)

    def genre_page(genre: str, page: int):
        items = corpus.by_genre(genre)
        pages = max(1, -(-len(items) // PAGE_TEXTS))
        page = max(0, min(page, pages - 1))
        rows = []
        for t in items[page * PAGE_TEXTS:(page + 1) * PAGE_TEXTS]:
            mark = "🔊" if t.audio else "📄"
            dur = f" · {fmt_dur(t.duration)}" if t.duration else ""
            rows.append([(f"{mark} {t.title_ru}{dur}", f"t:{idx(t)}")])
        nav = []
        if page > 0:
            nav.append(("◀️", f"g:{genre}:{page - 1}"))
        nav.append((f"{page + 1}/{pages}", "noop"))
        if page < pages - 1:
            nav.append(("▶️", f"g:{genre}:{page + 1}"))
        rows.append(nav)
        rows.append([("⬅️ Разделы", "cat")])
        name = items[0].genre_ru if items else genre
        return f"<b>{name}</b> · {len(items)}\n🔊 Есть аудио, 📄 только текст.", kb(rows)

    @r.message(Command("list"))
    @r.message(menu_button(T.BTN_CATALOG))
    async def catalog(m: Message):
        text, markup = catalog_root()
        await m.answer(text, reply_markup=markup)

    @r.callback_query(F.data == "cat")
    async def cb_catalog(c: CallbackQuery):
        text, markup = catalog_root()
        await c.message.edit_text(text, reply_markup=markup)
        await c.answer()

    @r.callback_query(F.data.startswith("g:"))
    async def cb_genre(c: CallbackQuery):
        _, g, page = c.data.split(":")
        text, markup = genre_page(g, int(page))
        await c.message.edit_text(text, reply_markup=markup)
        await c.answer()

    @r.callback_query(F.data == "noop")
    async def cb_noop(c: CallbackQuery):
        await c.answer()

    def source_block(t: Text) -> str:
        credits = " · ".join(t.source_authors + t.source_publisher)
        lines = [html.escape(credits)] if credits else []
        if t.source_url:
            label = "Источник записи"
            if t.source_authors:
                label = "Оригинал в архиве Cambridge"
            elif t.preview_end > t.preview_start:
                label = "Полная запись на сайте источника"
            links = [f'<a href="{html.escape(t.source_url, quote=True)}">{label}</a>']
            for url in t.source_license_url:
                version = url.rstrip("/").rsplit("/", 1)[-1]
                license_label = f"CC BY-NC-ND {version}" if "/licenses/by-nc-nd/" in url else "Лицензия"
                links.append(f'<a href="{html.escape(url, quote=True)}">{html.escape(license_label)}</a>')
            lines.append(" · ".join(links))
        if t.text_source_url:
            lines.append(f'<a href="{html.escape(t.text_source_url, quote=True)}">Печатный текст</a>')
        return "\n".join(["<b>Источник</b>", *lines]) if lines else ""

    def text_card(t: Text):
        public = visible_sentences(t)
        blocks = [f"<b>{html.escape(t.title_ru)}</b>"
                  + (f" <i>({html.escape(t.title_en)})</i>" if t.title_en else "")]
        details = []
        who = t.speaker_names
        if who:
            details.append(html.escape(who))
        meta = [x for x in (t.genre_ru, f"{t.dialect} говор" if t.dialect else "",
                            t.place, t.year) if x]
        if t.duration:
            meta.append(fmt_dur(t.duration))
        if t.sentences:
            forms = ("фрагмент", "фрагмента", "фрагментов") if t.id.startswith("recording_") else (
                "предложение", "предложения", "предложений")
            meta.append(plural(len(t.sentences), *forms))
        if meta:
            details.append(f"<i>{html.escape(' · '.join(meta))}</i>")
        if not t.audio:
            details.append("Доступен только текст.")
        elif not t.aligned and not t.id.startswith("catalog_"):
            details.append("Эту запись можно слушать только целиком.")
        if t.partial:
            covered = t.sentences[-1].end
            details.append(f"Текст есть до отметки {fmt_dur(covered)}.")
        if details:
            blocks.append("\n".join(details))
        if t.note:
            blocks.append(html.escape(t.note))
        if t.description:
            description = t.description[:1400] + ("…" if len(t.description) > 1400 else "")
            blocks.append(f"<b>Описание</b>\n{html.escape(description)}")
        first = public[0].cyr if public else ""
        if first:
            excerpt = html.escape(first[:200]) + ("…" if len(first) > 200 else "")
            blocks.append(f"<b>Фрагмент расшифровки</b>\n<i>{excerpt}</i>")
        if source := source_block(t):
            blocks.append(source)
        i = idx(t)
        rows = []
        if t.full_audio:
            rows.append([("Слушать целиком", f"f:{i}")])
        elif t.preview_audio:
            rows.append([("Слушать фрагмент", f"f:{i}")])
        if t.aligned:
            rows.append([(segment_button(t), f"s:{i}:1")])
        if public or transcript_fragments(t):
            rows.append([(transcript_button(t), f"x:{i}:0")])
        rows.append([("К списку", f"g:{t.genre}:{corpus.by_genre(t.genre).index(t) // PAGE_TEXTS}")])
        return "\n\n".join(blocks), kb(rows)

    @r.callback_query(F.data.startswith("t:"))
    async def cb_text(c: CallbackQuery):
        t = by_idx(c.data.split(":")[1])
        text, markup = text_card(t)
        try:
            await c.message.edit_text(text, reply_markup=markup)
        except TelegramBadRequest:
            await c.message.answer(text, reply_markup=markup)
        await c.answer()

    def segment_button(t: Text) -> str:
        return "По фрагментам" if t.id.startswith("recording_") else "По предложениям"

    def transcript_button(t: Text) -> str:
        return "Расшифровка" if t.id.startswith(("catalog_", "recording_")) else "Текст с переводом"

    def visible_sentences(t: Text) -> list[Sentence]:
        approved = storage.approved_transcripts()
        return [s for candidate in t.sentences if (s := candidate.public_text(approved)) is not None]

    def transcript_fragments(t: Text) -> list[Sentence]:
        if t.genre == "recordings_kalmyk":
            return [s for s in t.sentences if s.cyr.strip()]
        return []

    async def send_full(m: Message, t: Text, user_id: int):
        path = t.full_audio or t.preview_audio
        if path is None:
            await m.answer("Аудио сейчас недоступно. Текст можно открыть в карточке.")
            return
        is_preview = path.parent.name == "preview"
        event = "preview" if is_preview else "full"
        storage.log(user_id, event, t.id)
        cap = f"<b>{html.escape(t.title_ru)}</b>"
        if t.speaker_names:
            cap += f" · {html.escape(t.speaker_names)}"
        if is_preview:
            cap += f"\nФрагмент {fmt_dur(t.preview_start)}–{fmt_dur(t.preview_end)}."
        source = "\n\n" + source_block(t) if t.source_authors else ""
        if t.description:
            brief = html.escape(t.description[:500]) + ("…" if len(t.description) > 500 else "")
            description = f"\n\n<b>Описание</b>\n{brief}"
            if len(cap) + len(description) + len(source) <= 1000:
                cap += description
        cap += source
        i = idx(t)
        actions = []
        if transcript_fragments(t) or visible_sentences(t):
            actions.append((transcript_button(t), f"x:{i}:0"))
        if t.aligned:
            actions.append((segment_button(t), f"s:{i}:1"))
        rows = [actions]
        rows.append([("К записи", f"t:{i}")])
        await m.bot.send_chat_action(m.chat.id, "upload_voice")
        duration = t.preview_end - t.preview_start if is_preview else t.duration
        cache_key = f"{event}:{t.id}"
        if path.parent.parent.name == "cambridge":
            cache_key += ":cambridge"
        await send_audio_file(m, path, cache_key, cap, kb(rows), duration)

    @r.callback_query(F.data.startswith("f:"))
    async def cb_full(c: CallbackQuery):
        t = by_idx(c.data.split(":")[1])
        await c.answer("Отправляю…")
        await send_full(c.message, t, c.from_user.id)

    # ---------------------------------------------------------------- текст целиком
    def text_pages(t: Text, script: str, lang: str) -> List[str]:
        pages, cur = [], ""
        for s in visible_sentences(t):
            tr = translation(s, lang)
            label = T.TRANSCRIPT_LABELS.get(s.transcript_kind)
            timestamp = f" · {fmt_dur(s.start)}" if label else ""
            block = f"<b>{s.n}.</b>{timestamp} {kalmyk(s, script)}\n"
            if tr:
                block += f"<i>{tr}</i>\n"
            if label:
                block += f"<i>{label}</i>\n"
            block += "\n"
            if len(cur) + len(block) > PAGE_CHARS and cur:
                pages.append(cur)
                cur = ""
            cur += block
        if cur:
            pages.append(cur)
        return pages or ["Проверенной расшифровки пока нет."]

    def fragment_transcript(t: Text, fragments: list[Sentence], page: int, script: str):
        page = max(0, min(page, len(fragments) - 1))
        draft = fragments[page]
        sentence = draft.public_text(storage.approved_transcripts()) or draft
        label = T.TRANSCRIPT_LABELS.get(sentence.transcript_kind, "")
        timing = f"{fmt_dur(sentence.start)}–{fmt_dur(sentence.end)}"
        blocks = [
            f"<b>{html.escape(t.title_ru)}</b>\nФрагмент {sentence.n}/{len(t.sentences)} · {timing}",
            kalmyk(sentence, script),
        ]
        if label:
            blocks.insert(1, f"<i>{label}</i>")

        i = idx(t)
        rows = []
        if t.clip(sentence.n):
            rows.append([("Слушать фрагмент", f"s:{i}:{sentence.n}")])
        nav = []
        if page > 0:
            nav.append(("◀ Предыдущий", f"xp:{i}:{page - 1}"))
        if page < len(fragments) - 1:
            nav.append(("Следующий ▶", f"xp:{i}:{page + 1}"))
        rows.extend([nav, [("К записи", f"t:{i}")]])
        return "\n\n".join(blocks), kb(rows)

    @r.callback_query(F.data.startswith("xp:"))
    @r.callback_query(F.data.startswith("x:"))
    async def cb_fulltext(c: CallbackQuery):
        action, i, page = c.data.split(":")
        t = by_idx(i)
        st = storage.settings(c.from_user.id)
        if fragments := transcript_fragments(t):
            text, markup = fragment_transcript(t, fragments, int(page), st["script"])
            if action == "xp":
                await c.message.edit_text(text, reply_markup=markup)
            else:
                await c.message.answer(text, reply_markup=markup)
            await c.answer()
            return
        pages = text_pages(t, st["script"], st["lang"])
        page = max(0, min(int(page), len(pages) - 1))
        head = f"<b>{html.escape(t.title_ru)}</b>"
        if len(pages) > 1:
            head += f" · стр. {page + 1}/{len(pages)}"
        rows = []
        if page < len(pages) - 1:
            rows.append([("Следующая страница", f"x:{i}:{page + 1}")])
        rows.append([("К записи", f"t:{i}")])
        await c.message.answer(f"{head}\n\n{pages[page]}", reply_markup=kb(rows))
        await c.answer()

    # ---------------------------------------------------------------- предложения
    def sentence_caption(s: Sentence, t: Text, st: dict, spoiler: Optional[bool] = None) -> str:
        on = bool(st["spoiler"]) if spoiler is None else spoiler
        head = f"<b>{html.escape(t.title_ru)}</b> · {s.n}/{len(t.sentences)}"
        public = s.public_text(storage.approved_transcripts())
        if public is None:
            return head
        s = public
        out = f"{head}\n\n{spoil(kalmyk(s, st['script']), on)}"
        label = T.TRANSCRIPT_LABELS.get(s.transcript_kind)
        if label:
            out += f"\n<i>{label}</i>"
        tr = translation(s, st["lang"]).strip()
        if tr:
            out += f"\n\n{spoil('<i>' + tr + '</i>', on)}"
        return out if len(out) <= 990 else head

    def sentence_kb(t: Text, n: int):
        i, total = idx(t), len(t.sentences)
        nav = []
        if n > 1:
            nav.append(("◀️", f"s:{i}:{n - 1}"))
        nav.append(("🔁", f"s:{i}:{n}"))
        if n < total:
            nav.append(("▶️", f"s:{i}:{n + 1}"))
        actions = [("Медленнее (0,75×)", f"sl:{i}:{n}")]
        if t.sentences[n - 1].public_text(storage.approved_transcripts()) is not None:
            actions.append(("Сообщить об ошибке", f"er:{i}:{n}"))
        links = [("К записи", f"t:{i}")]
        if fragments := transcript_fragments(t):
            page = next((page for page, sentence in enumerate(fragments) if sentence.n == n), 0)
            links.insert(0, ("Расшифровка", f"x:{i}:{page}"))
        elif visible_sentences(t):
            links.insert(0, ("Весь текст", f"x:{i}:0"))
        return kb([nav, actions, links])

    async def send_sentence(m: Message, t: Text, n: int, user_id: int, slow: bool = False):
        s = t.sentences[n - 1]
        st = storage.settings(user_id)
        clip = t.clip(n)
        cap = sentence_caption(s, t, st)
        if not clip:
            await m.answer(cap + "\n\nДля этого предложения нет отдельного аудио.",
                           reply_markup=sentence_kb(t, n))
            return
        storage.log(user_id, "slow" if slow else "sentence", f"{t.id}:{n}")
        version = s.annotation_key if t.id.startswith("recording_") else ""
        if slow:
            clip = await slow_version(clip, version)
            if clip is None:
                await m.answer("Не удалось замедлить запись. Попробуйте ещё раз.")
                return
            cap = "🐢 " + cap
        key = f"{'slow' if slow else 'sent'}:{t.id}:{n}"
        if version:
            key += f":{version}"
        if t.source_authors:
            credits = source_block(t)
            if len(cap) + len(credits) + 2 <= 1000:
                cap += "\n\n" + credits
        await send_audio_file(m, clip, key, cap, sentence_kb(t, n),
                              s.duration / (0.75 if slow else 1))

    async def slow_version(clip: Path, version: str) -> Optional[Path]:
        filename = f"{clip.stem}-{version}{clip.suffix}" if version else clip.name
        out = (cache_dir or AUDIO) / "slow" / clip.parent.name / filename
        if out.exists():
            return out
        out.parent.mkdir(parents=True, exist_ok=True)
        async with slow_lock:
            proc = await asyncio.create_subprocess_exec(
                "ffmpeg", "-y", "-v", "error", "-i", str(clip), "-af", "atempo=0.75",
                "-c:a", "libopus", "-b:a", "32k", "-application", "voip", str(out),
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE)
            _, err = await proc.communicate()
        if proc.returncode:
            log.error("ffmpeg slow failed: %s", err.decode()[-300:])
            return None
        return out

    @r.callback_query(F.data.startswith("s:"))
    async def cb_sentence(c: CallbackQuery):
        _, i, n = c.data.split(":")
        await c.answer()
        await send_sentence(c.message, by_idx(i), int(n), c.from_user.id)

    @r.callback_query(F.data.startswith("sl:"))
    async def cb_slow(c: CallbackQuery):
        _, i, n = c.data.split(":")
        await c.answer("Замедляю…")
        await send_sentence(c.message, by_idx(i), int(n), c.from_user.id, slow=True)

    # ---------------------------------------------------------------- случайное
    @r.message(Command("random"))
    @r.message(menu_button(T.BTN_RANDOM))
    async def random_text(m: Message):
        await send_full(m, corpus.random_text(), m.from_user.id)

    @r.message(Command("sentence"))
    @r.message(menu_button(T.BTN_SENTENCE))
    async def random_sentence(m: Message):
        s = corpus.random_sentence()
        await send_sentence(m, corpus.texts[s.text_id], s.n, m.from_user.id)

    # ---------------------------------------------------------------- диктант
    async def new_dictation(m: Message, state: FSMContext, user_id: int):
        s = corpus.random_sentence(max_len=6.0, min_words=3, max_words=8)
        t = corpus.texts[s.text_id]
        await state.set_state(Mode.dictation)
        await state.update_data(text_id=t.id, n=s.n)
        storage.log(user_id, "dictation", f"{t.id}:{s.n}")
        i = idx(t)
        await m.answer(T.DICTATION_TASK)
        await send_audio_file(m, t.clip(s.n), f"sent:{t.id}:{s.n}", "",
                              kb([[("Медленнее", f"sl:{i}:{s.n}")]]), s.duration)

    @r.message(Command("dictation"))
    @r.message(menu_button(T.BTN_DICTATION))
    async def dictation(m: Message, state: FSMContext):
        await new_dictation(m, state, m.from_user.id)

    @r.callback_query(F.data == "d")
    async def cb_dictation(c: CallbackQuery, state: FSMContext):
        await c.answer()
        await new_dictation(c.message, state, c.from_user.id)

    @r.message(StateFilter(Mode.dictation), Command("skip"))
    async def dictation_skip(m: Message, state: FSMContext):
        data = await state.get_data()
        await state.clear()
        s = corpus.sentence(data["text_id"], data["n"])
        t = corpus.texts[s.text_id]
        st = storage.settings(m.from_user.id)
        await m.answer(f"В записи было так\n\n{html.escape(s.cyr)}\n<i>{translation(s, st['lang'])}</i>",
                       reply_markup=kb([[("Ещё диктант", "d"), ("Открыть в записи", f"s:{idx(t)}:{s.n}")]]))

    # ---------------------------------------------------------------- тест
    async def new_quiz(m: Message, user_id: int):
        s = corpus.random_sentence(max_len=12.0, min_words=3)
        t = corpus.texts[s.text_id]
        st = storage.settings(user_id)
        lang = "en" if st["lang"] == "en" else "ru"
        opts, right = quiz_options(corpus, s, lang)
        i = idx(t)
        storage.log(user_id, "quiz", f"{t.id}:{s.n}")
        body = "Выберите перевод фразы.\n\n" + "\n".join(
            f"{k + 1}. {html.escape(o)}" for k, o in enumerate(opts))
        await send_audio_file(m, t.clip(s.n), f"sent:{t.id}:{s.n}", "", None, s.duration)
        await m.answer(body, reply_markup=kb([
            [(str(k + 1), f"qa:{i}:{s.n}:{k}:{right}") for k in range(len(opts))],
            [("Медленнее", f"sl:{i}:{s.n}")]]))

    @r.message(Command("quiz"))
    @r.message(menu_button(T.BTN_QUIZ))
    async def quiz(m: Message):
        await new_quiz(m, m.from_user.id)

    @r.callback_query(F.data == "q")
    async def cb_quiz(c: CallbackQuery):
        await c.answer()
        await new_quiz(c.message, c.from_user.id)

    @r.callback_query(F.data.startswith("qa:"))
    async def cb_quiz_answer(c: CallbackQuery):
        _, i, n, pick, right = c.data.split(":")
        t = by_idx(i)
        s = t.sentences[int(n) - 1]
        ok = pick == right
        storage.answer(c.from_user.id, "quiz", t.id, int(n), 1.0 if ok else 0.0)
        verdict = "Верно." if ok else f"Правильный вариант — {int(right) + 1}."
        await c.answer()
        try:
            await c.message.edit_reply_markup(reply_markup=None)
        except TelegramBadRequest:
            pass
        await c.message.answer(
            f"{verdict}\n\n{html.escape(s.cyr)}\n<i>{html.escape(s.ru)}</i>",  # в тестах только предложения с переводом
            reply_markup=kb([[("Ещё фраза", "q"), ("Открыть в записи", f"s:{i}:{n}")]]))

    # ---------------------------------------------------------------- поиск
    @r.message(Command("search"))
    @r.message(menu_button(T.BTN_SEARCH))
    async def search_prompt(m: Message, command: CommandObject | None = None):
        if command and command.args:
            await do_search(m, command.args)
        else:
            await m.answer(T.SEARCH_PROMPT)

    def mark(text: str, q: str) -> str:
        a, b = highlight(text, q)
        if a < 0:
            return html.escape(text)
        return html.escape(text[:a]) + "<b>" + html.escape(text[a:b]) + "</b>" + html.escape(text[b:])

    def results_page(user_id: int, page: int):
        q, res = last_search[user_id]
        st = storage.settings(user_id)
        pages = max(1, -(-len(res) // PAGE_RESULTS))
        page = max(0, min(page, pages - 1))
        chunk = res[page * PAGE_RESULTS:(page + 1) * PAGE_RESULTS]
        more = "+" if len(res) >= 200 else ""
        lines = [f"«{html.escape(q)}» · {len(res)}{more}\n"]
        buttons = []
        for k, s in enumerate(chunk, page * PAGE_RESULTS + 1):
            t = corpus.texts[s.text_id]
            kal = mark(s.lat, q) if st["script"] == "lat" and s.lat else mark(
                s.cyr[:360] + "…" if len(s.cyr) > 360 else s.cyr, q
            )
            tr = mark(s.en if st["lang"] == "en" else s.ru, q) or "перевода нет"
            icon = "🔊" if t.clip(s.n) else "📄"
            lines.append(f"<b>{k}.</b> {icon} <i>{html.escape(t.title_ru)}</i>, #{s.n}\n{kal}\n— {tr}\n")
            buttons.append((f"{icon} {k}", f"s:{idx(t)}:{s.n}"))
        nav = []
        if page > 0:
            nav.append(("◀️", f"sr:{page - 1}"))
        if pages > 1:
            nav.append((f"{page + 1}/{pages}", "noop"))
        if page < pages - 1:
            nav.append(("▶️", f"sr:{page + 1}"))
        return "\n".join(lines), kb([buttons, nav])

    async def do_search(m: Message, q: str):
        q = q.strip()[:100]
        res = corpus.search(q, approved=storage.approved_transcripts())
        storage.log(m.from_user.id, "search", q)
        if not res:
            await m.answer(T.NO_RESULTS.format(q=html.escape(q)))
            return
        last_search[m.from_user.id] = (q, res)
        text, markup = results_page(m.from_user.id, 0)
        await m.answer(text, reply_markup=markup)

    @r.callback_query(F.data.startswith("sr:"))
    async def cb_results(c: CallbackQuery):
        if c.from_user.id not in last_search:
            await c.answer("Эти результаты устарели. Введите запрос ещё раз.", show_alert=True)
            return
        text, markup = results_page(c.from_user.id, int(c.data.split(":")[1]))
        try:
            await c.message.edit_text(text, reply_markup=markup)
        except TelegramBadRequest:
            pass
        await c.answer()

    # ---------------------------------------------------------------- ошибки в тексте
    @r.callback_query(F.data.startswith("er:"))
    async def cb_report(c: CallbackQuery, state: FSMContext):
        _, i, n = c.data.split(":")
        t = by_idx(i)
        storage.log(c.from_user.id, "report", f"{t.id}:{n}")
        await state.set_state(Mode.report)
        await state.update_data(text_id=t.id, n=int(n))
        await c.answer()
        await c.message.answer(T.REPORT_ASK)

    @r.message(StateFilter(Mode.report), Command("skip"))
    async def report_skip(m: Message, state: FSMContext):
        await state.clear()
        await m.answer("Спасибо, сообщение об ошибке получил.")

    @r.message(StateFilter(Mode.report), F.text, ~F.text.startswith("/"))
    async def report_text(m: Message, state: FSMContext):
        data = await state.get_data()
        await state.clear()
        storage.log(m.from_user.id, "correction", f"{data['text_id']}:{data['n']}\t{m.text}")
        await m.answer(T.REPORT_THANKS)
        for a in admins:
            try:
                await m.bot.send_message(
                    a, f"⚠️ Правка {data['text_id']} #{data['n']} от {m.from_user.id}:\n"
                       f"{html.escape(m.text)}")
            except Exception:
                pass

    # ---------------------------------------------------------------- настройки
    SCRIPTS = {"cyr": "Кириллица", "lat": "Латиница", "both": "Обе"}
    LANGS = {"ru": "Русский", "en": "Английский", "both": "Оба"}

    def settings_view(user_id: int):
        st = storage.settings(user_id)
        rows = [[(("• " if st["script"] == k else "") + v, f"set:script:{k}")
                 for k, v in SCRIPTS.items()],
                [(("• " if st["lang"] == k else "") + v, f"set:lang:{k}") for k, v in LANGS.items()],
                [(f"Текст под спойлером · {'вкл.' if st['spoiler'] else 'выкл.'}",
                  f"set:spoiler:{0 if st['spoiler'] else 1}")],
                [(f"Пунктуация в расшифровке · {'вкл.' if st['asr_punctuation'] else 'выкл.'}",
                  f"set:asr_punctuation:{0 if st['asr_punctuation'] else 1}")]]
        stats = storage.user_stats(user_id)
        text = "<b>Настройки</b>\n\nВыберите, как показывать калмыцкий текст и перевод."
        q = stats.get("quiz")
        if q:
            answers = plural(q[0], "ответ", "ответа", "ответов")
            text += f"\n\nУгадай перевод · {answers}, {q[1] * 100:.0f}% верных"
        d = stats.get("dictation")
        if d:
            attempts = plural(d[0], "попытка", "попытки", "попыток")
            text += f"\n\nДиктант · {attempts}, в среднем {d[1] * 100:.0f}% слов совпало"
        return text, kb(rows)

    @r.message(Command("settings"))
    @r.message(menu_button(T.BTN_SETTINGS))
    async def settings(m: Message):
        storage.touch(m.from_user.id)
        text, markup = settings_view(m.from_user.id)
        await m.answer(text, reply_markup=markup)

    @r.callback_query(F.data.regexp(
        r"^set:(?:script:(?:cyr|lat|both)|lang:(?:ru|en|both)|(?:spoiler|asr_punctuation):[01])$"
    ))
    async def cb_set(c: CallbackQuery):
        _, key, val = c.data.split(":")
        storage.set_setting(c.from_user.id, key, int(val) if key in {"spoiler", "asr_punctuation"} else val)
        text, markup = settings_view(c.from_user.id)
        try:
            await c.message.edit_text(text, reply_markup=markup)
        except TelegramBadRequest:
            pass
        await c.answer("Сохранено")

    # ---------------------------------------------------------------- админ
    @r.message(Command("stats"))
    async def stats(m: Message):
        if m.from_user.id not in admins:
            return
        s = storage.global_stats()
        ev = "\n".join(f"{k}: {n}" for k, n in s["events"])
        await m.answer(f"Пользователей: {s['users']} (за неделю {s['week']})\n\n{ev}")

    # ---------------------------------------------------------------- свободный текст
    @r.message(StateFilter(Mode.dictation), F.text, ~F.text.startswith("/"))
    async def dictation_answer(m: Message, state: FSMContext):
        data = await state.get_data()
        await state.clear()
        s = corpus.sentence(data["text_id"], data["n"])
        t = corpus.texts[s.text_id]
        score, diff = dictation_score(s.cyr, m.text)
        storage.answer(m.from_user.id, "dictation", t.id, s.n, score)
        st = storage.settings(m.from_user.id)
        await m.answer(
            f"Совпало {score * 100:.0f}% слов.\n\n{diff}\n\n<i>{translation(s, st['lang'])}</i>\n\n"
            "<s>Лишнее или неточное</s>, <b>исправление</b>, <u>пропуск</u>.",
            reply_markup=kb([[("Ещё диктант", "d"), ("Открыть в записи", f"s:{idx(t)}:{s.n}")]]))

    register_annotations(r, corpus, storage, admins, kb, send_audio_file, source_block)

    @r.message(F.text, ~F.text.startswith("/"))
    async def free_text(m: Message):
        await do_search(m, m.text)

    return r
