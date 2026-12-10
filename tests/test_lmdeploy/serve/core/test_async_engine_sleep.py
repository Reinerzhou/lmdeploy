# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import APIRouter, FastAPI

from lmdeploy.messages import PytorchEngineConfig
from lmdeploy.serve.core.async_engine import AsyncEngine
from lmdeploy.serve.openai.endpoints.management import register
from lmdeploy.serve.utils.server_utils import EngineSleepingMiddleware


def make_engine(vmm):
    engine = AsyncEngine.__new__(AsyncEngine)
    engine.backend = 'pytorch'
    engine.backend_config = PytorchEngineConfig(kv_cache_vmm=vmm)
    engine.is_sleeping = False
    engine.sleeping_tags = set()
    engine.epoch = 7
    sessions = {1: object(), 2: object()}

    async def abort():
        sessions.clear()

    engine.session_mgr = SimpleNamespace(sessions=sessions, async_abort_all=AsyncMock(side_effect=abort))
    engine.engine = SimpleNamespace(
        sleep=AsyncMock(side_effect=NotImplementedError('KV VMM sleep is unsupported.') if vmm else None),
        wakeup=Mock(),
    )
    return engine


def assert_unchanged(engine, sessions, tags):
    assert engine.is_sleeping is False
    assert engine.sleeping_tags is tags and not tags
    assert engine.epoch == 7
    assert engine.session_mgr.sessions == sessions
    engine.session_mgr.async_abort_all.assert_not_awaited()
    engine.engine.sleep.assert_not_awaited()
    engine.engine.wakeup.assert_not_called()


@pytest.mark.parametrize('level', [1, 2])
def test_vmm_sleep_rejected_before_public_state_and_sessions_change(level):
    engine = make_engine(True)
    sessions, tags = engine.session_mgr.sessions.copy(), engine.sleeping_tags
    with pytest.raises(NotImplementedError, match='KV VMM'):
        asyncio.run(engine.sleep(level))
    assert_unchanged(engine, sessions, tags)


@pytest.mark.parametrize('wakeup_tags', [None, [], ['weights'], ['kv_cache']])
def test_vmm_wakeup_rejected_before_public_state_changes(wakeup_tags):
    engine = make_engine(True)
    sessions, tags = engine.session_mgr.sessions.copy(), engine.sleeping_tags
    with pytest.raises(NotImplementedError, match='KV VMM'):
        engine.wakeup(wakeup_tags)
    assert_unchanged(engine, sessions, tags)


async def request(app, method, path, query='', body=None):
    messages = []

    async def receive():
        return {'type': 'http.request', 'body': json.dumps(body or {}).encode(), 'more_body': False}

    async def send(message):
        messages.append(message)

    scope = dict(type='http', asgi={'version': '3.0'}, http_version='1.1', method=method,
                 scheme='http', path=path, raw_path=path.encode(), query_string=query.encode(),
                 root_path='', headers=[(b'content-type', b'application/json')],
                 server=('testserver', 80), client=('127.0.0.1', 1234))
    await app(scope, receive, send)
    status = next(message['status'] for message in messages if message['type'] == 'http.response.start')
    body = b''.join(message.get('body', b'') for message in messages if message['type'] == 'http.response.body')
    return status, json.loads(body) if body else None


def make_app(engine):
    app = FastAPI()
    router = APIRouter()
    register(router, SimpleNamespace(async_engine=engine))
    app.include_router(router)
    app.add_middleware(EngineSleepingMiddleware, is_sleeping=lambda: engine.is_sleeping)

    @app.post('/v1/chat/completions')
    async def inference():
        return {'served': True}

    return app


@pytest.mark.parametrize('level', [1, 2])
def test_http_vmm_sleep_rejection_keeps_inference_available(level):
    async def run():
        engine = make_engine(True)
        sessions, tags = engine.session_mgr.sessions.copy(), engine.sleeping_tags
        app = make_app(engine)
        for _ in range(2):
            status, body = await request(app, 'POST', '/sleep', f'level={level}')
            assert status == 400 and 'KV VMM' in body['message']
            for query in ('', 'tags=weights', 'tags=kv_cache'):
                status, body = await request(app, 'POST', '/wakeup', query)
                assert status == 400 and 'KV VMM' in body['message']
            assert_unchanged(engine, sessions, tags)
            assert await request(app, 'GET', '/is_sleeping') == (200, {'is_sleeping': False})
            assert await request(app, 'POST', '/v1/chat/completions') == (200, {'served': True})

    asyncio.run(run())


@pytest.mark.parametrize('level', [1, 2])
def test_non_vmm_sleep_and_wakeup_still_gate_inference(level):
    async def run():
        engine = make_engine(False)
        app = make_app(engine)
        assert await request(app, 'POST', '/sleep', f'level={level}') == (200, None)
        assert engine.is_sleeping and engine.sleeping_tags == {'weights', 'kv_cache'}
        assert engine.epoch == 8 and not engine.session_mgr.sessions
        engine.session_mgr.async_abort_all.assert_awaited_once()
        engine.engine.sleep.assert_awaited_once_with(level)
        assert (await request(app, 'POST', '/v1/chat/completions'))[0] == 503
        assert await request(app, 'POST', '/wakeup') == (200, None)
        assert not engine.is_sleeping and not engine.sleeping_tags
        assert set(engine.engine.wakeup.call_args.args[0]) == {'weights', 'kv_cache'}
        assert await request(app, 'POST', '/v1/chat/completions') == (200, {'served': True})

    asyncio.run(run())


@pytest.mark.parametrize(('method', 'path', 'body'), [
    ('GET', '/update_weights_from_ipc', None),
    ('POST', '/update_weights', {'serialized_named_tensors': {}}),
    ('POST', '/update_weights_from_ipc', {'zmq_handles': {}}),
    ('POST', '/init_weights_update_group',
     {'master_address': 'localhost', 'master_port': 12345, 'rank_offset': 0, 'world_size': 1, 'group_name': 'test'}),
    ('POST', '/update_weights_from_distributed', {'names': [], 'dtypes': [], 'shapes': [], 'group_name': 'test'}),
])
def test_http_vmm_weight_update_capability(method, path, body):
    from lmdeploy.pytorch.engine.engine import Engine

    engine = make_engine(True)
    backend = object.__new__(Engine)
    backend.cache_config = engine.backend_config
    backend.executor = Mock()
    backend.executor.get_checkpoint_engine_status.return_value = []
    engine.engine = backend

    status, response = asyncio.run(request(make_app(engine), method, path, body=body))
    assert status == (200 if method == 'GET' else 400)
    assert 'KV VMM' in response['message']
    if method == 'GET':
        assert response['ready'] is False
    assert not backend.executor.mock_calls
