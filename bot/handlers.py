"""Обработчики команд и сообщений Telegram."""
from datetime import datetime, timedelta
from pathlib import Path

from aiogram import Router, F
from aiogram.types import Message
from aiogram.filters import Command, CommandObject
from aiogram.enums import ParseMode
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup

from config import ALLOWED_USER_ID
from log_helper import get_log
from storage import db
from storage.files import save_file
from storage.models import Note
from core.llm_client import generate_summary_and_tags, generate_weekly_summary, generate_dialogue_reply_with_tools
from core.embeddings import get_embedding
from core import memory
from core import dialogue as dialogue_store
from processing.text_extractor import extract_text
from processing.image_ocr import extract_text_from_image
from processing.preprocessing import prepare_content_for_note

log = get_log()
router = Router()


class SearchStates(StatesGroup):
    waiting_query = State()


# --- Проверка доступа (один пользователь) ---
def deny_message() -> str:
    return "Доступ запрещён. Бот предназначен для одного пользователя."

def check_user(user_id: int) -> bool:
    if ALLOWED_USER_ID is None:
        return True  # не задан — разрешаем всем (для отладки)
    return user_id == ALLOWED_USER_ID


# --- Текстовая заметка: сохранение + БД + ChromaDB ---
async def save_text_note(user_id: int, content: str, source_type: str = "text", file_path: str | None = None) -> int | None:
    content = (content or "").strip()
    if not content:
        return None
    content = prepare_content_for_note(content)
    log.info("Пользователь %s: новая заметка (тип=%s)", user_id, source_type)
    summary, tags = generate_summary_and_tags(content)
    note_id = db.create_note(user_id, content, summary, tags, source_type, file_path)
    emb = get_embedding(content)
    memory.add_note(note_id, user_id, emb, summary, tags, source_type)
    return note_id


# --- Команды ---
@router.message(Command("start"))
async def cmd_start(msg: Message, state: FSMContext):
    await state.clear()
    if not check_user(msg.from_user.id):
        await msg.answer(deny_message())
        return
    log.info("Команда /start от user_id=%s", msg.from_user.id)
    await msg.answer(
        "<b>Привет! Я MindVault</b> — твой архив мыслей и идей.\n\n"
        "Отправь текст, документ (PDF/DOCX/TXT/MD) или фото — я сохраню и проиндексирую.\n\n"
        "<b>Команды:</b>\n"
        "• /help — справка\n"
        "• /last — последние заметки\n"
        "• /search &lt;запрос&gt; — поиск по смыслу\n"
        "• /weekly — сводка за неделю\n"
        "• /note &lt;id&gt; — просмотр заметки\n"
        "• /delete &lt;id&gt; — удалить\n"
        "• /edittags &lt;id&gt; теги — изменить теги",
        parse_mode=ParseMode.HTML,
    )


@router.message(Command("help"))
async def cmd_help(msg: Message, state: FSMContext):
    await state.clear()
    if not check_user(msg.from_user.id):
        await msg.answer(deny_message())
        return
    await msg.answer(
        "Команды:\n"
        "/last [N] — последние N заметок (по умолчанию 5)\n"
        "/search <запрос> — поиск по смыслу\n"
        "/weekly — сводка за последнюю неделю\n"
        "/note <id> — показать заметку по ID\n"
        "/delete <id> — удалить заметку\n"
        "/edittags <id> теги — изменить теги заметки\n\n"
        "Любой текст без команды — новая заметка. Документы и фото — сохраняются и обрабатываются автоматически."
    )


@router.message(Command("last"))
async def cmd_last(msg: Message, command: CommandObject, state: FSMContext):
    await state.clear()
    if not check_user(msg.from_user.id):
        await msg.answer(deny_message())
        return
    n = 5
    if command.args and command.args.strip().isdigit():
        n = min(int(command.args.strip()), 20)
    log.info("Команда /last, N=%s", n)
    notes = db.get_last_notes(msg.from_user.id, limit=n)
    if not notes:
        await msg.answer("Пока нет заметок.")
        return
    lines = []
    for note in notes:
        lines.append(note.to_short_display())
        lines.append("")
    await msg.answer("\n".join(lines)[:4000])


@router.message(Command("note"))
async def cmd_note(msg: Message, command: CommandObject, state: FSMContext):
    await state.clear()
    if not check_user(msg.from_user.id):
        await msg.answer(deny_message())
        return
    if not command.args or not command.args.strip().isdigit():
        await msg.answer("Использование: /note <id>")
        return
    note_id = int(command.args.strip())
    log.info("Просмотр заметки id=%s", note_id)
    note = db.get_note_by_id(note_id, msg.from_user.id)
    if not note:
        await msg.answer("Заметка не найдена.")
        return
    await msg.answer(note.to_full_display()[:4000])


@router.message(Command("delete"))
async def cmd_delete(msg: Message, command: CommandObject, state: FSMContext):
    await state.clear()
    if not check_user(msg.from_user.id):
        await msg.answer(deny_message())
        return
    if not command.args or not command.args.strip().isdigit():
        await msg.answer("Использование: /delete <id>")
        return
    note_id = int(command.args.strip())
    log.info("Удаление заметки id=%s", note_id)
    ok = db.delete_note(note_id, msg.from_user.id)
    if ok:
        memory.delete_note_from_memory(note_id, msg.from_user.id)
        await msg.answer("Заметка удалена.")
    else:
        await msg.answer("Заметка не найдена или уже удалена.")


@router.message(Command("edittags"))
async def cmd_edittags(msg: Message, command: CommandObject, state: FSMContext):
    await state.clear()
    if not check_user(msg.from_user.id):
        await msg.answer(deny_message())
        return
    args = (command.args or "").strip().split(maxsplit=1)
    if len(args) < 2 or not args[0].isdigit():
        await msg.answer("Использование: /edittags <id> новые теги")
        return
    note_id, new_tags = int(args[0]), args[1]
    log.info("Изменение тегов заметки id=%s", note_id)
    ok = db.update_note_tags(note_id, msg.from_user.id, new_tags)
    if ok:
        await msg.answer("Теги обновлены.")
    else:
        await msg.answer("Заметка не найдена.")


def _do_search(user_id: int, query: str) -> str:
    """Выполнить поиск по смыслу, вернуть текст ответа."""
    emb = get_embedding(query)
    note_ids = memory.search_notes(user_id, emb, top_k=5)
    if not note_ids:
        return "По смыслу ничего не найдено."
    notes = db.get_notes_by_ids(user_id, note_ids)
    order = {n.id: i for i, n in enumerate(notes)}
    notes.sort(key=lambda n: order.get(n.id, 999))
    lines = [note.to_short_display(80) for note in notes]
    return ("\n\n".join(lines))[:4000]


@router.message(Command("search"))
async def cmd_search(msg: Message, command: CommandObject, state: FSMContext):
    if not check_user(msg.from_user.id):
        await msg.answer(deny_message())
        return
    await state.clear()
    query = (command.args or "").strip()
    if not query:
        await state.set_state(SearchStates.waiting_query)
        await msg.answer("Введи поисковый запрос (одним сообщением):")
        return
    log.info("Поиск по запросу: %s", query[:50])
    try:
        text = _do_search(msg.from_user.id, query)
        await msg.answer(text)
    except Exception as e:
        log.info("Ошибка поиска: %s", e)
        await msg.answer("Ошибка при поиске. Попробуй позже.")


@router.message(SearchStates.waiting_query, F.text, ~F.text.startswith("/"))
async def cmd_search_followup(msg: Message, state: FSMContext):
    if not check_user(msg.from_user.id):
        await msg.answer(deny_message())
        return
    await state.clear()
    query = (msg.text or "").strip()
    if not query:
        await msg.answer("Запрос пустой. Напиши текст для поиска или /search <запрос>.")
        return
    log.info("Поиск по запросу (след. сообщение): %s", query[:50])
    try:
        text = _do_search(msg.from_user.id, query)
        await msg.answer(text)
    except Exception as e:
        log.info("Ошибка поиска: %s", e)
        await msg.answer("Ошибка при поиске. Попробуй позже.")


@router.message(Command("weekly"))
async def cmd_weekly(msg: Message, state: FSMContext):
    await state.clear()
    if not check_user(msg.from_user.id):
        await msg.answer(deny_message())
        return
    since = datetime.utcnow() - timedelta(days=7)
    log.info("Сводка за неделю")
    notes = db.get_notes_for_period(msg.from_user.id, since)
    if not notes:
        await msg.answer("За последнюю неделю заметок нет.")
        return
    summaries_and_tags = [(n.summary, n.tags) for n in notes]
    summary_text = generate_weekly_summary(summaries_and_tags)
    await msg.answer("Сводка за неделю:\n\n" + summary_text[:4000])


# --- Текст без команды = диалог + сохранение как заметка ---
@router.message(F.text, ~F.text.startswith("/"))
async def handle_text_note(msg: Message):
    if not check_user(msg.from_user.id):
        await msg.answer(deny_message())
        return
    text = (msg.text or "").strip()
    if not text:
        return
    user_id = msg.from_user.id
    try:
        # 1) Короткая память + релевантные заметки из долгой
        history = dialogue_store.get_history(user_id)
        emb = get_embedding(text)
        note_ids = memory.search_notes(user_id, emb, top_k=5)
        notes = db.get_notes_by_ids(user_id, note_ids) if note_ids else []
        order = {n.id: i for i, n in enumerate(notes)}
        notes.sort(key=lambda n: order.get(n.id, 999))
        relevant_notes = [
            f"• [{n.id}] {n.summary} — {(n.content[:200] + '…') if len(n.content) > 200 else n.content}"
            for n in notes
        ]
        # 2) Сохранить сообщение пользователя как заметку (как раньше)
        await save_text_note(user_id, text, "text")
        # 3) Ответ с учётом истории, заметок и инструментов (поиск, погода, крипто, калькулятор)
        reply = generate_dialogue_reply_with_tools(history, relevant_notes, text)
        dialogue_store.append(user_id, "user", text)
        dialogue_store.append(user_id, "assistant", reply)
        await msg.answer(reply)
    except Exception as e:
        log.info("Ошибка диалога/заметки: %s", e)
        await msg.answer("Ошибка. Попробуй ещё раз.")


# --- Документы: PDF, DOCX, TXT, MD ---
@router.message(F.document)
async def handle_document(msg: Message):
    if not check_user(msg.from_user.id):
        await msg.answer(deny_message())
        return
    doc = msg.document
    name = doc.file_name or "file"
    suffix = Path(name).suffix.lower()
    if suffix not in (".pdf", ".docx", ".txt", ".md"):
        await msg.answer("Поддерживаются только PDF, DOCX, TXT и MD.")
        return
    log.info("Получен документ: %s", name)
    try:
        from aiogram import Bot
        bot = msg.bot
        file = await bot.get_file(doc.file_id)
        data = await bot.download_file(file.file_path)
        content_bytes = data.read()
        path = save_file(content_bytes, name, "docs")
        text = extract_text(path)
        if not text or not text.strip():
            await msg.answer("Не удалось извлечь текст из документа.")
            return
        file_path_str = str(path)
        note_id = await save_text_note(msg.from_user.id, text, "file", file_path_str)
        if note_id:
            await msg.answer(f"Документ сохранён как заметка, id={note_id}.")
        else:
            await msg.answer("Не удалось сохранить заметку.")
    except Exception as e:
        log.info("Ошибка обработки документа: %s", e)
        await msg.answer("Ошибка при обработке документа.")


# --- Фото: OCR ---
@router.message(F.photo)
async def handle_photo(msg: Message):
    if not check_user(msg.from_user.id):
        await msg.answer(deny_message())
        return
    photo = msg.photo[-1]
    log.info("Получено фото, file_id=%s", photo.file_id)
    try:
        from aiogram import Bot
        bot = msg.bot
        file = await bot.get_file(photo.file_id)
        data = await bot.download_file(file.file_path)
        content_bytes = data.read()
        path = save_file(content_bytes, "photo.jpg", "images")
        text = extract_text_from_image(path)
        if text and text.strip():
            file_path_str = str(path)
            note_id = await save_text_note(msg.from_user.id, text, "image", file_path_str)
            if note_id:
                await msg.answer(f"Фото сохранено как заметка (OCR), id={note_id}.")
            else:
                await msg.answer("Не удалось сохранить заметку.")
        else:
            db.create_note(
                msg.from_user.id,
                "(no_text_found)",
                "Изображение без распознанного текста",
                "#image",
                "image",
                str(path),
            )
            await msg.answer("Текст на изображении не найден. Заметка создана с пометкой «без текста».")
    except Exception as e:
        log.info("Ошибка обработки фото: %s", e)
        await msg.answer("Ошибка при обработке фото (проверь логи).")
