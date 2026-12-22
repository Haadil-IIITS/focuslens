"""Optional single-user export for the local FastAPI server."""
import json
import os
import re
import sqlite3
from contextlib import closing
from ipaddress import ip_address
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request


def local_only(request: Request):
    # No user accounts: never expose a shared workspace writer to remote clients.
    try:
        local = request.client and ip_address(request.client.host).is_loopback
    except ValueError:
        local = False
    origin = request.headers.get('origin')
    if (not local or request.url.hostname not in {'localhost', '127.0.0.1', '::1'}
            or (origin and origin != f'{request.url.scheme}://{request.url.netloc}')
            or request.headers.get('sec-fetch-site') not in (None, 'same-origin', 'none')
            or any(h in request.headers for h in ('forwarded', 'x-forwarded-for', 'x-forwarded-host'))):
        raise HTTPException(403, 'Notion export is restricted to the local owner.')


def rich_text(text: str) -> list[dict]:
    # At most 2,000 UTF-16 units per item even with non-BMP characters.
    if len(text) > 100_000:
        raise HTTPException(413, 'A single block is too large for Notion.')
    return [{'type': 'text', 'text': {'content': text[i:i + 1000]}}
            for i in range(0, len(text), 1000)]


def block(kind: str, text: str, **options) -> dict:
    return {'object': 'block', 'type': kind, kind: {'rich_text': rich_text(text), **options}}


def note_to_blocks(text: str, diagram: str | None = None) -> list[dict]:
    blocks, seen_diagrams = [], set()
    parent = None
    lines = iter(text.expandtabs(4).splitlines())
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        indent = len(raw) - len(raw.lstrip())
        if line.startswith('```'):
            language = 'mermaid' if line[3:].strip().lower() == 'mermaid' else 'plain text'
            source = []
            for part in lines:
                if part.strip() == '```':
                    break
                source.append(part)
            code = '\n'.join(source).strip()
            if code:
                blocks.append(block('code', code, language=language))
                if language == 'mermaid':
                    seen_diagrams.add(code)
        elif match := re.fullmatch(r'(#{1,6})\s+(.+)', line):
            blocks.append(block(f'heading_{min(len(match[1]), 3)}', match[2]))
        elif match := re.fullmatch(r'([-*+•]|\d+[.)])\s+(.+)', line):
            kind = 'numbered_list_item' if match[1][0].isdigit() else 'bulleted_list_item'
            item = block(kind, match[2])
            if parent and indent > parent[0]:
                parent[1].setdefault('children', []).append(item)
            else:
                blocks.append(item)
                parent = (indent, item[kind])
            continue
        elif len(line) <= 100 and (line.endswith(':') or re.fullmatch(r'\*\*[^*]+\*\*', line)):
            blocks.append(block('heading_2', line.removeprefix('**').removesuffix('**')))
        else:
            blocks.append(block('paragraph', line))
        parent = None

    if diagram and diagram.strip():
        source = diagram.strip()
        fenced = re.fullmatch(r'```(?:mermaid)?\s*\n(.*?)\n```', source, re.I | re.S)
        if fenced:
            source = fenced[1].strip()
        if source and source not in seen_diagrams:
            blocks.append(block('code', source, language='mermaid'))
    return blocks


def read_note(db_path: str, note_id: int) -> dict:
    if not 1 <= note_id <= 2**63 - 1:
        raise HTTPException(404, 'Note not found.')
    with closing(sqlite3.connect(db_path)) as db:
        db.row_factory = sqlite3.Row
        columns = {col['name'] for col in db.execute('PRAGMA table_info(notes)')}
        query = ('SELECT topic, content, diagram FROM notes WHERE id = ?' if 'diagram' in columns
                 else 'SELECT topic, content, NULL AS diagram FROM notes WHERE id = ?')
        note = db.execute(query, (note_id,)).fetchone()
    if note is None:
        raise HTTPException(404, 'Note not found.')
    return dict(note)


def notion_request(db_path: str, note_id: int | None = None):
    key = os.getenv('NOTION_API_TOKEN', '').strip() or os.getenv('NOTION_API_KEY', '').strip()
    database = os.getenv('NOTION_DATABASE_ID', '').strip()
    if not key or not database:
        raise HTTPException(503, 'Notion is disabled. Configure both Notion environment variables.')
    try:
        database = str(UUID(database))
    except ValueError:
        raise HTTPException(503, 'NOTION_DATABASE_ID must be a database UUID.') from None
    try:
        from notion_client import Client
        from notion_client.errors import HTTPResponseError, RequestTimeoutError
        from httpx import HTTPError
    except ImportError:
        raise HTTPException(503, 'Install notion-client to enable export.') from None

    if note_id is not None:
        note = read_note(db_path, note_id)
        children = note_to_blocks(note['content'] or '', note['diagram'])
        title = rich_text((note['topic'] or 'Untitled').strip() or 'Untitled')
        if (len(children) > 100 or any(len(b[b['type']].get('children', [])) > 100 for b in children)
                or len(json.dumps([children, title]).encode()) > 480_000):
            raise HTTPException(413, 'Note exceeds a single Notion page request. Split it before exporting.')
    try:
        with Client(auth=key, notion_version='2025-09-03', timeout_ms=15000, retry=False) as client:
            db = client.databases.retrieve(database_id=database)
            sources = db.get('data_sources', [])
            if db.get('in_trash') or len(sources) != 1:
                raise HTTPException(409, 'Choose an active Notion database with exactly one data source.')
            source_id = sources[0]['id']
            source = client.data_sources.retrieve(data_source_id=source_id)
            name = next((k for k, v in source['properties'].items() if v['type'] == 'title'), None)
            if not name or source.get('in_trash'):
                raise HTTPException(409, 'An active data source with a title property is required.')
            if note_id is None:
                return {'status': 'ok', 'readable': True, 'write_tested': False}
            page = client.pages.create(parent={'type': 'data_source_id', 'data_source_id': source_id},
                                       properties={name: {'title': title}}, children=children)
            return {'status': 'ok', 'page_id': page['id'], 'url': page.get('url')}
    except (HTTPResponseError, RequestTimeoutError, HTTPError, KeyError, ValueError, TypeError):
        raise HTTPException(502, 'Notion request failed. Check database access and capabilities. Check for an existing page before retrying.') from None


def notion_router(db_path: str) -> APIRouter:
    router = APIRouter(prefix='/notion', dependencies=[Depends(local_only)])

    @router.post('/test-connection')
    def test_connection():
        return notion_request(db_path)

    @router.post('/push/{note_id}')
    def push(note_id: int):
        return notion_request(db_path, note_id)

    return router
