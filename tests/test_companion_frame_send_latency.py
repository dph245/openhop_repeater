"""Exercise the real frame command reader while radio TX is still pending."""

import asyncio
import struct
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from openhop_core import LocalIdentity
from openhop_core.companion.constants import (
    CMD_GET_DEVICE_TIME,
    CMD_SEND_CHANNEL_TXT_MSG,
    CMD_SEND_LOGIN,
    CMD_SEND_TXT_MSG,
    CMD_SYNC_NEXT_MESSAGE,
    ERR_CODE_NOT_FOUND,
    FRAME_INBOUND_PREFIX,
    FRAME_OUTBOUND_PREFIX,
    OPENHOP_CHANNEL_TXT_SCOPED,
    PUSH_CODE_LOGIN_SUCCESS,
    PUSH_CODE_MSG_WAITING,
    PUSH_CODE_SEND_CONFIRMED,
    RESP_CODE_CURR_TIME,
    RESP_CODE_CONTACT_MSG_RECV,
    RESP_CODE_ERR,
    RESP_CODE_OK,
    RESP_CODE_SENT,
    TXT_TYPE_PLAIN,
    TXT_TYPE_SIGNED_PLAIN,
)
from openhop_core.companion.models import Contact
from openhop_core.protocol.constants import (
    CONTACT_TYPE_ROOM_SERVER,
    PAYLOAD_TYPE_ANON_REQ,
    PAYLOAD_TYPE_GRP_TXT,
    PAYLOAD_TYPE_TXT_MSG,
)

from repeater.companion import bridge as bridge_module
from repeater.companion.bridge import RepeaterCompanionBridge
from repeater.companion.frame_server import CompanionFrameServer
from repeater.handler_helpers.login import LoginHelper
from repeater.handler_helpers.room_server import RoomServer
from repeater.handler_helpers.text import TextHelper
from repeater.packet_router import PacketRouter

PEER = LocalIdentity(seed=b"\x22" * 32).get_public_key()
ORIGIN = "0xd0"
TIMESTAMP = struct.pack("<I", 123456)
DIRECT = bytes([CMD_SEND_TXT_MSG, TXT_TYPE_PLAIN, 0]) + TIMESTAMP + PEER[:6] + b"hello"
CHANNEL = bytes([CMD_SEND_CHANNEL_TXT_MSG, TXT_TYPE_PLAIN, 0]) + TIMESTAMP + b"hello"
SCOPED = (
    bytes([CMD_SEND_CHANNEL_TXT_MSG, OPENHOP_CHANNEL_TXT_SCOPED, 0])
    + TIMESTAMP
    + b"\x34" * 16
    + b"hello"
)
GET_TIME = bytes([CMD_GET_DEVICE_TIME])


@pytest_asyncio.fixture
async def companion(monkeypatch):
    monkeypatch.setattr(bridge_module, "_FRAME_TEXT_TX_QUEUE_SIZE", 2)
    release_tx = asyncio.Event()
    radio_calls = asyncio.Queue()
    fail_next = False

    async def transmit(packet, metadata, *, local_transmission):
        nonlocal fail_next
        assert local_transmission
        radio_calls.put_nowait(packet)
        await release_tx.wait()
        failed, fail_next = fail_next, False
        return not failed

    def fail_tx():
        nonlocal fail_next
        fail_next = True

    router = PacketRouter(SimpleNamespace(repeater_handler=transmit))
    bridge = RepeaterCompanionBridge(
        LocalIdentity(seed=b"\x11" * 32),
        partial(router.inject_packet, origin_hash=ORIGIN),
        companion_hash=ORIGIN,
    )
    bridge.add_update_contact(Contact(public_key=PEER, name="Peer", out_path_len=0))
    bridge.set_channel(0, "Test", b"\x33" * 16)
    server = CompanionFrameServer(bridge, companion_hash=ORIGIN, client_idle_timeout_sec=None)
    server._write_queue = asyncio.Queue()
    server._setup_push_callbacks()
    reader = asyncio.StreamReader()
    writer_task = asyncio.create_task(asyncio.Event().wait())
    frame_task = asyncio.create_task(server._read_client_frames(reader, writer_task))

    def send(*commands):
        for data in commands:
            reader.feed_data(struct.pack("<BH", FRAME_INBOUND_PREFIX, len(data)) + data)

    async def response():
        frame = await asyncio.wait_for(server._write_queue.get(), 1)
        prefix, size = struct.unpack_from("<BH", frame)
        payload = frame[3:]
        assert prefix == FRAME_OUTBOUND_PREFIX and size == len(payload)
        return payload

    try:
        yield SimpleNamespace(
            bridge=bridge,
            router=router,
            send=send,
            response=response,
            radio_calls=radio_calls,
            release_tx=release_tx,
            fail_tx=fail_tx,
        )
    finally:
        frame_task.cancel()
        writer_task.cancel()
        await asyncio.gather(frame_task, writer_task, return_exceptions=True)
        await bridge.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command, reply, payload_type",
    [
        (DIRECT, RESP_CODE_SENT, PAYLOAD_TYPE_TXT_MSG),
        (CHANNEL, RESP_CODE_OK, PAYLOAD_TYPE_GRP_TXT),
        (SCOPED, RESP_CODE_OK, PAYLOAD_TYPE_GRP_TXT),
    ],
    ids=["direct", "channel", "scoped-channel"],
)
async def test_send_reply_and_next_command_precede_radio_completion(
    companion, command, reply, payload_type
):
    companion.send(command, GET_TIME)
    packet = await asyncio.wait_for(companion.radio_calls.get(), 1)
    assert packet.get_payload_type() == payload_type
    assert packet._injected_origin_hash == ORIGIN
    accepted = await companion.response()
    assert accepted[0] == reply
    assert (await companion.response())[0] == RESP_CODE_CURR_TIME
    assert companion.router.queue.empty()

    companion.release_tx.set()
    assert await asyncio.wait_for(companion.router.queue.get(), 1) is packet
    if command == DIRECT:
        assert len(accepted) == 10 and accepted[1] == 0
        (tag,) = struct.unpack_from("<I", accepted, 2)
        assert tag != 0
        assert await companion.bridge._try_confirm_send(tag)
        assert (await companion.response())[:5] == bytes([PUSH_CODE_SEND_CONFIRMED]) + accepted[2:6]


@pytest.mark.asyncio
async def test_full_queue_rejects_new_send_and_preserves_accepted_order(companion):
    companion.send(CHANNEL)
    first = await asyncio.wait_for(companion.radio_calls.get(), 1)
    assert (await companion.response())[0] == RESP_CODE_OK

    companion.send(DIRECT, SCOPED, CHANNEL, GET_TIME)
    assert (await companion.response())[0] == RESP_CODE_SENT
    assert (await companion.response())[0] == RESP_CODE_OK
    assert await companion.response() == bytes([RESP_CODE_ERR, ERR_CODE_NOT_FOUND])
    assert (await companion.response())[0] == RESP_CODE_CURR_TIME

    companion.release_tx.set()
    second = await asyncio.wait_for(companion.radio_calls.get(), 1)
    third = await asyncio.wait_for(companion.radio_calls.get(), 1)
    assert [first.get_payload_type(), second.get_payload_type(), third.get_payload_type()] == [
        PAYLOAD_TYPE_GRP_TXT,
        PAYLOAD_TYPE_TXT_MSG,
        PAYLOAD_TYPE_GRP_TXT,
    ]
    assert [await asyncio.wait_for(companion.router.queue.get(), 1) for _ in range(3)] == [
        first,
        second,
        third,
    ]
    assert companion.radio_calls.empty()


@pytest.mark.asyncio
async def test_failed_radio_send_does_not_send_a_second_reply_or_stop_tx_queue(companion, caplog):
    companion.fail_tx()
    companion.send(CHANNEL, DIRECT)
    assert (await companion.response())[0] == RESP_CODE_OK
    assert (await companion.response())[0] == RESP_CODE_SENT
    failed = await asyncio.wait_for(companion.radio_calls.get(), 1)

    companion.release_tx.set()
    sent = await asyncio.wait_for(companion.router.queue.get(), 1)
    assert sent is not failed and sent.get_payload_type() == PAYLOAD_TYPE_TXT_MSG
    assert "queued text TX failed" in caplog.text
    companion.send(GET_TIME)
    assert (await companion.response())[0] == RESP_CODE_CURR_TIME


@pytest.mark.asyncio
async def test_bridge_send_outside_frame_dispatch_still_waits_for_tx(companion):
    send_task = asyncio.create_task(companion.bridge.send_channel_message(0, "API send"))
    try:
        packet = await asyncio.wait_for(companion.radio_calls.get(), 1)
        assert not send_task.done()
        companion.release_tx.set()
        assert await asyncio.wait_for(send_task, 1)
        assert await asyncio.wait_for(companion.router.queue.get(), 1) is packet
    finally:
        send_task.cancel()
        await asyncio.gather(send_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_stopping_bridge_cancels_inflight_tx_and_discards_waiting_packets(companion):
    companion.send(CHANNEL, DIRECT)
    assert (await companion.response())[0] == RESP_CODE_OK
    assert (await companion.response())[0] == RESP_CODE_SENT
    await asyncio.wait_for(companion.radio_calls.get(), 1)

    await asyncio.wait_for(companion.bridge.stop(), 1)
    companion.release_tx.set()
    companion.send(CHANNEL)
    assert await companion.response() == bytes([RESP_CODE_ERR, ERR_CODE_NOT_FOUND])
    assert companion.router.queue.empty()
    assert companion.radio_calls.empty()


def _register_local_room(companion):
    router = companion.router
    router.daemon.companion_bridges = {int(ORIGIN, 16): companion.bridge}
    router.daemon.login_helper = LoginHelper(None, router.inject_packet)
    room = LocalIdentity(seed=b"\x22" * 32)
    router.daemon.login_helper.register_identity(
        "Room", room, config={"settings": {"admin_password": "test-room"}}
    )
    return room.get_public_key()


@pytest.mark.asyncio
@pytest.mark.parametrize("path_len, path", [(-1, b""), (0x80, b""), (0x82, b"\x42" * 6)])
async def test_local_room_login_completes_while_radio_is_blocked(companion, path_len, path):
    room_key = _register_local_room(companion)
    companion.bridge.add_update_contact(
        Contact(
            public_key=room_key,
            name="Room",
            adv_type=CONTACT_TYPE_ROOM_SERVER,
            out_path_len=path_len,
            out_path=path,
        )
    )

    companion.send(bytes([CMD_SEND_LOGIN]) + room_key + b"test-room")
    assert (await companion.response())[0] == RESP_CODE_SENT
    assert (await companion.response())[:8] == bytes([PUSH_CODE_LOGIN_SUCCESS, 1]) + room_key[:6]
    acl = companion.router.daemon.login_helper.get_acl_for_identity(room_key[0])
    assert acl.get_client(companion.bridge.get_public_key()).is_admin()
    assert companion.radio_calls.empty()


@pytest.mark.asyncio
async def test_remote_room_with_colliding_hash_still_uses_radio(companion):
    room_key = _register_local_room(companion)
    remote_key = LocalIdentity(seed=(31).to_bytes(32, "little")).get_public_key()
    assert remote_key != room_key and remote_key[0] == room_key[0]
    companion.bridge.add_update_contact(
        Contact(public_key=remote_key, name="Remote Room", adv_type=CONTACT_TYPE_ROOM_SERVER)
    )

    companion.send(bytes([CMD_SEND_LOGIN]) + remote_key + b"test-room")
    packet = await asyncio.wait_for(companion.radio_calls.get(), 1)
    assert packet.get_payload_type() == PAYLOAD_TYPE_ANON_REQ
    companion.release_tx.set()
    assert (await companion.response())[0] == RESP_CODE_SENT


@pytest.mark.asyncio
async def test_local_room_login_with_wrong_password_is_not_forwarded(companion):
    room_key = _register_local_room(companion)
    companion.bridge.add_update_contact(
        Contact(public_key=room_key, name="Room", adv_type=CONTACT_TYPE_ROOM_SERVER)
    )

    companion.send(bytes([CMD_SEND_LOGIN]) + room_key + b"incorrect", GET_TIME)
    assert (await companion.response())[0] == RESP_CODE_SENT
    assert (await companion.response())[0] == RESP_CODE_CURR_TIME
    acl = companion.router.daemon.login_helper.get_acl_for_identity(room_key[0])
    assert acl.get_client(companion.bridge.get_public_key()) is None
    assert companion.radio_calls.empty()


@pytest.mark.asyncio
@pytest.mark.parametrize("multi_acks", [0, 1])
async def test_new_room_post_reaches_companion_and_advances_sync_without_radio(companion, multi_acks):
    router = companion.router
    room_key = _register_local_room(companion)
    companion.bridge.set_other_params(0, 0, 0, multi_acks)
    companion.bridge.add_update_contact(
        Contact(
            public_key=room_key,
            name="Room",
            adv_type=CONTACT_TYPE_ROOM_SERVER,
            out_path_len=2,
            out_path=b"\x11\x22",
        )
    )
    companion.send(bytes([CMD_SEND_LOGIN]) + room_key + b"test-room")
    assert (await companion.response())[0] == RESP_CODE_SENT
    assert (await companion.response())[0] == PUSH_CODE_LOGIN_SUCCESS

    helper = router.daemon.login_helper
    acl = helper.get_acl_for_identity(room_key[0])
    client = acl.get_client(companion.bridge.get_public_key())
    client.out_path_len = 2
    client.out_path = bytearray(b"\x33\x44")
    db = MagicMock()
    db.get_client_sync.return_value = None
    room = RoomServer(
        room_hash=room_key[0],
        room_name="Room",
        local_identity=helper.handlers[room_key[0]].local_identity,
        sqlite_handler=db,
        packet_injector=router.inject_packet,
        acl=acl,
        local_room_delivery=router.deliver_local_room_post,
    )
    author_key = LocalIdentity(seed=b"\x33" * 32).get_public_key()
    assert await room.add_post(author_key, "new post", 123456)
    saved = db.insert_room_message.call_args.kwargs
    assert await room.push_post_to_client(client, saved)

    assert await companion.response() == bytes([PUSH_CODE_MSG_WAITING])
    companion.send(bytes([CMD_SYNC_NEXT_MESSAGE]))
    response = await companion.response()
    assert response[:9] == (
        bytes([RESP_CODE_CONTACT_MSG_RECV]) + room_key[:6] + bytes([0xFF, TXT_TYPE_SIGNED_PLAIN])
    )
    assert response[13:] == author_key[:4] + b"new post"
    assert db.upsert_client_sync.call_args.kwargs["sync_since"] == saved["post_timestamp"]
    assert db.upsert_client_sync.call_args.kwargs["pending_ack_crc"] == 0
    if multi_acks:
        # Also let the staggered regular ACK run after the first (multi-)ACK.
        await asyncio.sleep(0.35)
    assert companion.radio_calls.empty()


@pytest.mark.asyncio
async def test_companion_posts_to_logged_in_local_room_without_radio(companion):
    router = companion.router
    room_key = _register_local_room(companion)
    companion.bridge.add_update_contact(
        Contact(public_key=room_key, name="Room", adv_type=CONTACT_TYPE_ROOM_SERVER)
    )
    companion.send(bytes([CMD_SEND_LOGIN]) + room_key + b"test-room")
    assert (await companion.response())[0] == RESP_CODE_SENT
    assert (await companion.response())[0] == PUSH_CODE_LOGIN_SUCCESS

    login = router.daemon.login_helper
    room_identity = login.handlers[room_key[0]].local_identity
    helper = TextHelper(None, router.inject_packet, acl_dict=login.get_acl_dict())
    router.daemon.text_helper = helper
    helper.register_identity("Room", room_identity, identity_type="room_server")
    room = MagicMock()
    room.add_post = AsyncMock(return_value=True)
    helper.room_servers[room_key[0]] = room
    acl = login.get_acl_for_identity(room_key[0])
    client = acl.get_client(companion.bridge.get_public_key())
    timestamp = struct.pack("<I", client.last_timestamp + 1)
    command = bytes([CMD_SEND_TXT_MSG, TXT_TYPE_PLAIN, 0]) + timestamp + room_key[:6] + b"post"
    companion.send(command)
    assert (await companion.response())[0] == RESP_CODE_SENT
    assert (await companion.response())[0] == PUSH_CODE_SEND_CONFIRMED
    room.add_post.assert_awaited_once()
    assert room.add_post.await_args.kwargs["message_text"] == "post"
    assert companion.radio_calls.empty()


@pytest.mark.asyncio
async def test_direct_message_between_local_companions_without_radio(companion):
    router = companion.router
    recipient = RepeaterCompanionBridge(
        LocalIdentity(seed=b"\x22" * 32),
        partial(router.inject_packet, origin_hash=f"0x{PEER[0]:02x}"),
    )
    sender_key = companion.bridge.get_public_key()
    recipient.add_update_contact(Contact(public_key=sender_key, name="Sender"))
    router.daemon.companion_bridges = {sender_key[0]: companion.bridge, PEER[0]: recipient}
    try:
        companion.send(DIRECT)
        assert (await companion.response())[0] == RESP_CODE_SENT
        assert (await companion.response())[0] == PUSH_CODE_SEND_CONFIRMED
        assert recipient.sync_next_message().text == "hello"
        assert companion.radio_calls.empty()
    finally:
        await recipient.stop()
