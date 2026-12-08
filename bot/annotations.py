import html
import logging
import random

from aiogram import F, Router
from aiogram.filters import Command, StateFilter
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.types import CallbackQuery, Message

from . import texts
from .corpus import Corpus
from .storage import Storage


class AnnotationInput(StatesGroup):
    correction = State()


def register_annotations(router: Router, corpus: Corpus, storage: Storage, admins: set, keyboard,
                         send_audio, source_lines):
    clips = {}
    for recording in corpus.texts.values():
        for sentence in recording.sentences:
            if (sentence.transcript_kind == "automatic" and 12 <= sentence.duration <= 28
                    and 0 < len(sentence.cyr) <= 1500 and (path := recording.clip(sentence.n))):
                clips[sentence.annotation_key] = (recording, sentence, path)

    logging.getLogger(__name__).info("Отрывков для разметки: %d", len(clips))

    def options(token):
        return keyboard([[("Верно", f"an:yes:{token}"), ("Исправить", f"an:edit:{token}")],
                         [("Не рассказ", f"an:no:{token}"), ("Пропустить", f"an:skip:{token}")]])

    def next_button():
        return keyboard([[("Следующий отрывок", "an:next")]])

    async def send_clip(message: Message, user_id: int):
        resolved, suggestions = storage.annotation_choices(user_id)
        keys = [key for key in clips if key not in resolved]
        if not keys:
            await message.answer("Пока нет отрывков для разметки.")
            return
        review = [key for key in keys if key in suggestions] if user_id in admins else []
        key = random.choice(review or keys)
        recording, sentence, path = clips[key]
        shown = (suggestions[key] or sentence.cyr) if key in review else sentence.cyr
        token = storage.record_annotation_prompt(user_id, key, shown)
        caption = f"<b>{html.escape(recording.title_ru[:200])}</b>"
        if recording.source_authors:
            caption += "\n" + "\n".join(source_lines(recording))
        await send_audio(message, path, f"annotate:{key}", caption, duration=sentence.duration)
        label = "Автоматическая расшифровка"
        if key in review:
            label = "Вариант участника" if suggestions[key] else "Участник отметил, что это не рассказ"
        await message.answer(
            f"{texts.ANNOTATION_INSTRUCTIONS}\n\n{label}\n<code>{html.escape(shown)}</code>",
            reply_markup=options(token),
        )

    @router.message(Command("annotate"))
    @router.message(F.text == texts.BTN_ANNOTATE)
    async def start(message: Message):
        if message.chat.type != "private":
            await message.answer("Откройте личный чат с ботом и отправьте /annotate.")
            return
        await send_clip(message, message.from_user.id)

    @router.callback_query(F.data == "an:next")
    async def next_clip(callback: CallbackQuery, state: FSMContext):
        await state.clear()
        await callback.answer()
        if callback.message.chat.type == "private":
            await send_clip(callback.message, callback.from_user.id)

    @router.callback_query(F.data.regexp(r"^an:(yes|edit|no|skip):[0-9a-f]{16}$"))
    async def decide(callback: CallbackQuery, state: FSMContext):
        _, action, token = callback.data.split(":")
        user_id = callback.from_user.id
        prompt = storage.annotation_prompt(user_id, token)
        if not prompt or prompt[0] not in clips:
            await callback.answer("Этот отрывок уже закрыт.")
            return
        await state.clear()
        if action == "edit":
            await state.set_state(AnnotationInput.correction)
            await state.update_data(annotation_token=token)
            await callback.answer()
            await callback.message.answer("Пришлите исправленный текст целиком. /skip отменит правку.")
            return
        key, shown = prompt
        _, sentence, _ = clips[key]
        decision = {"yes": "correct", "no": "not_narration", "skip": "skip"}[action]
        saved = storage.annotate(user_id, key, sentence, decision, shown if action == "yes" else None,
                                 user_id in admins)
        await callback.answer()
        await callback.message.answer("Сохранено." if saved else "Этот отрывок уже закрыт.",
                                      reply_markup=next_button())

    @router.message(StateFilter(AnnotationInput.correction), Command("skip"))
    async def cancel(message: Message, state: FSMContext):
        await state.clear()
        await message.answer("Правка отменена.", reply_markup=next_button())

    @router.message(StateFilter(AnnotationInput.correction), F.text, ~F.text.startswith("/"))
    async def receive_correction(message: Message, state: FSMContext):
        corrected = message.text.strip()
        if not any(char.isalpha() for char in corrected) or len(corrected) > 1500:
            await message.answer("Пришлите исправленный текст отрывка до 1500 символов.")
            return
        token = (await state.get_data())["annotation_token"]
        await state.clear()
        user_id = message.from_user.id
        prompt = storage.annotation_prompt(user_id, token)
        if not prompt or prompt[0] not in clips:
            await message.answer("Этот отрывок уже закрыт.", reply_markup=next_button())
            return
        key, _ = prompt
        _, sentence, _ = clips[key]
        saved = storage.annotate(user_id, key, sentence, "correction", corrected, user_id in admins)
        await message.answer("Правка сохранена." if saved else "Этот отрывок уже закрыт.",
                             reply_markup=next_button())
