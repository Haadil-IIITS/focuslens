"""Run unittest discovery from backend/. No provider calls or user files required."""
import asyncio
import json
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import httpx
from fastapi import FastAPI

if __package__:
    from . import main, notion_export, visual_style
else:
    import main, notion_export, visual_style


class FeatureTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = str(self.root / 'notes.db')
        paths = patch.multiple(main, DB_PATH=self.db, SAMPLE_IMAGES_DIR=self.root / 'sample_images',
                              HANDWRITING_SAMPLES_DIR=str(self.root / 'uploads'),
                              STYLE_GUIDE_PATH=str(self.root / 'style_guide.txt'),
                              SAMPLE_NOTES_DIR=str(self.root / 'samples'))
        paths.start()
        self.addCleanup(paths.stop)
        main.init_db()
        main.save_note('Test topic', '# Test\n- point one\n  - detail\n1. second', [1.0])
        self.app = FastAPI()
        self.app.include_router(notion_export.notion_router(self.db))
        env = patch.dict(os.environ, NOTION_API_TOKEN='', NOTION_API_KEY=uuid4().hex,
                         NOTION_DATABASE_ID=str(uuid4()))
        env.start()
        self.addCleanup(env.stop)

    def post(self, route, host='127.0.0.1', **headers):
        async def send():
            transport = httpx.ASGITransport(app=self.app, client=(host, 5000))
            async with httpx.AsyncClient(transport=transport, base_url='http://localhost') as client:
                return await client.post('/notion/' + route, headers=headers)
        return asyncio.run(send())

    def test_photo_evidence_and_cache(self):
        main.SAMPLE_IMAGES_DIR.mkdir()
        Path(main.HANDWRITING_SAMPLES_DIR).mkdir()
        photo = main.SAMPLE_IMAGES_DIR / 'first.png'
        photo.touch()
        (Path(main.HANDWRITING_SAMPLES_DIR) / 'second.jpg').touch()
        images = []

        def respond(prompt, image_path=None):
            if not image_path:
                return 'Short phrases.'
            images.append(image_path)
            if image_path.endswith('.jpg'):
                return 'not JSON'
            return json.dumps({'transcription': '=> conclusion', 'structure': 'boxed headings',
                               'layout': 'left margin sketch', 'symbols': [
                                   {'mark': m, 'shape': 'parallel strokes', 'usage': 'before conclusion',
                                    'excerpt': '=> conclusion'} for m in ('=>', '>', '*', '=>')]})

        Path(main.STYLE_GUIDE_PATH).write_text('old profile')
        with patch.object(main, 'call_llm', side_effect=respond):
            guide = main.ensure_style_guide()
            self.assertEqual(guide, main.ensure_style_guide())
            self.assertEqual(len(images), 2)
            self.assertIn('left margin sketch', guide)
            prompt, _ = main._build_note_prompt('Test', guide, {}, topic_embedding=[1.0])
            self.assertIn('Use only these exact symbols when relevant: ["=>"]. Do not invent new symbols.', prompt)
            self.assertIn('Allowed marks: ["=>"]', main.regenerate_style_guide()['style_guide'])
            self.assertEqual(len(images), 4)
            photo.unlink()
            self.assertIn('Allowed marks: []', main.ensure_style_guide())

    def test_upload_and_reanalysis(self):
        main.SAMPLE_IMAGES_DIR.mkdir()
        (main.SAMPLE_IMAGES_DIR / 'reference.png').touch()
        async def send():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app),
                                         base_url='http://localhost') as client:
                result = await client.post('/upload-style', json={'filename': 'uploaded.png',
                                                                   'content_base64': 'YWJj'})
                self.assertEqual(result.json()['extracted_preview'], 'uploaded.png')
                self.assertEqual(result.json()['reference_photo_count'], 1)
                self.assertEqual(result.json()['photo_count'], 1)
                self.assertEqual((await client.post('/reanalyze-style')).status_code, 200)
                self.assertEqual((await client.post('/notion/push/1', headers={'origin': 'https://unrelated.invalid'})).status_code, 403)

        def vision(prompt, image_path=None):
            return json.dumps({'transcription': Path(image_path).name, 'symbols': []}) if image_path else 'brief'
        with patch.object(main, 'call_llm', side_effect=vision):
            asyncio.run(send())

    def test_text_and_failures_cannot_create_marks(self):
        with patch.object(main, 'call_llm', side_effect=RuntimeError('offline')):
            guide = main.generate_style_guide(['-> typed example'])
        self.assertIn('Allowed marks: []', guide)
        self.assertFalse(visual_style.valid_mark(chr(0x1F600)))
        self.assertIn('relevant: []', visual_style.symbol_instruction('old guide'))

    def test_token_selection(self):
        token = uuid4().hex
        legacy = os.environ['NOTION_API_KEY']
        for preferred, alternative, expected in [(token, '', token), (token, legacy, token), (' ', legacy, legacy)]:
            with self.subTest(), patch.dict(os.environ, NOTION_API_TOKEN=preferred, NOTION_API_KEY=alternative), \
                    patch('notion_client.Client') as client:
                api = client.return_value.__enter__.return_value
                api.databases.retrieve.return_value = {'data_sources': [{'id': str(uuid4())}]}
                api.data_sources.retrieve.return_value = {'properties': {'Title': {'type': 'title'}}}
                self.assertEqual(self.post('test-connection').status_code, 200)
                self.assertEqual(client.call_args.kwargs['auth'], expected)
                api.pages.create.assert_not_called()

    def test_optional_and_local_only(self):
        os.environ.pop('NOTION_API_KEY')
        self.assertEqual(self.post('push/1').status_code, 503)
        self.assertEqual(self.post('test-connection').status_code, 503)
        self.assertEqual(self.post('push/1', host='192.0.2.3').status_code, 403)
        self.assertEqual(self.post('push/1', origin='https://unrelated.invalid').status_code, 403)
        self.assertEqual(asyncio.run(main.health()), {'status': 'ok'})

    def test_legacy_database_and_fences(self):
        self.assertIsNone(notion_export.read_note(self.db, 1)['diagram'])
        self.assertEqual(self.post('push/99').status_code, 404)
        diagram = 'flowchart TD\n A --> B'
        fenced = f'```mermaid\n{diagram}\n```'
        blocks = notion_export.note_to_blocks('x' * 2400 + '\n' + fenced, diagram)
        self.assertEqual(len(blocks), 2)
        self.assertEqual(len(blocks[0]['paragraph']['rich_text']), 3)
        self.assertEqual(blocks[-1]['code']['language'], 'mermaid')

    def test_real_sdk_with_intercepted_http(self):
        with closing(sqlite3.connect(self.db)) as db:
            db.execute('ALTER TABLE notes ADD COLUMN diagram TEXT')
            db.execute('UPDATE notes SET diagram = ?', ('graph LR\nA-->B',))
            db.commit()
        calls = []
        source_id = str(uuid4())

        def respond(client, request, **kwargs):
            calls.append(request)
            if '/databases/' in request.url.path:
                data = {'data_sources': [{'id': source_id}]}
            elif '/data_sources/' in request.url.path:
                data = {'properties': {'Lecture': {'type': 'title'}}}
            else:
                data = {'id': 'created'}
            return httpx.Response(200, json=data, request=request)

        with patch.object(httpx.Client, 'send', respond):
            self.assertEqual(self.post('test-connection').status_code, 200)
            self.assertEqual([c.method for c in calls], ['GET', 'GET'])
            result = self.post('push/1')
            self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual([c.method for c in calls], ['GET', 'GET', 'GET', 'GET', 'POST'])
        payload = json.loads(calls[-1].content)
        self.assertEqual(payload['parent']['data_source_id'], source_id)
        self.assertIn('Lecture', payload['properties'])
        blocks = payload['children']
        self.assertEqual([b['type'] for b in blocks], ['heading_1', 'bulleted_list_item', 'numbered_list_item', 'code'])
        self.assertEqual(len(blocks[1]['bulleted_list_item']['children']), 1)
        self.assertEqual(blocks[-1]['code']['language'], 'mermaid')

    def test_errors_do_not_return_secrets(self):
        with patch.object(httpx.Client, 'send', side_effect=httpx.ConnectError(os.environ['NOTION_API_KEY'])):
            response = self.post('test-connection')
        self.assertEqual(response.status_code, 502)
        self.assertNotIn(os.environ['NOTION_API_KEY'], response.text)
