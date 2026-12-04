"""Receive NatNet packets and retain recent unlabeled marker samples."""

import logging
import socket
import struct
import sys
import time
from collections import deque
from pathlib import Path
from threading import Lock, current_thread

# The vendor SDK uses flat imports. Limit its search path to these imports.
_vendor_path = str(Path(__file__).with_name("vendor"))
sys.path.insert(0, _vendor_path)
try:
    import MoCapData
    from NatNetClient import NatNetClient
finally:
    sys.path.remove(_vendor_path)


class MarkerClient(NatNetClient):
    """Use the sample's transport, decoding only the marker frame sections."""

    def __init__(self):
        super().__init__()
        self.marker_sample = None
        self._marker_history = deque(maxlen=256)
        self._marker_history_lock = Lock()

    def marker_samples_after(self, timestamp):
        with self._marker_history_lock:
            return tuple(
                s
                for s in self._marker_history
                if timestamp is None or s[0] > timestamp
            )

    def _NatNetClient__process_message(self, data, print_level):
        if len(data) >= 4:
            message, size = struct.unpack_from("<HH", data)
            if message == self.NAT_FRAMEOFDATA:
                if size > len(data) - 4:
                    raise ValueError("Truncated NatNet frame")
                _, frame = self._NatNetClient__unpack_mocap_data(
                    data[4 : 4 + size], size, self.get_major(), self.get_minor()
                )
                self.mocap_data = frame
                # The vendor formats every marker even at print_level=0.
                # Keep the high-rate path free of that unused string work.
                return message
        return super()._NatNetClient__process_message(data, print_level)

    def shutdown(self):
        self.stop_threads = True
        for sock in (self.command_socket, self.data_socket):
            if sock is not None:
                try:
                    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as wake:
                        wake.sendto(
                            b"", (self.local_ip_address, sock.getsockname()[1])
                        )
                except OSError:
                    pass
                sock.close()
        for thread in (self.command_thread, self.data_thread):
            if thread is not None and thread is not current_thread():
                thread.join(timeout=0.2)
                if thread.is_alive():
                    logging.getLogger(__name__).warning(
                        "NatNet thread still shutting down: %s", thread.name
                    )

    def _NatNetClient__create_data_socket(self, port):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("" if self.use_multicast else self.local_ip_address, port))
            if self.use_multicast:
                sock.setsockopt(
                    socket.IPPROTO_IP,
                    socket.IP_ADD_MEMBERSHIP,
                    socket.inet_aton(self.multicast_address)
                    + socket.inet_aton(self.local_ip_address),
                )
            return sock
        except OSError:
            sock.close()
            raise

    def _NatNetClient__unpack_mocap_data(self, data, packet_size, major, minor):
        if major == 0:
            frame = MoCapData.MoCapData()
            frame.set_prefix_data(MoCapData.FramePrefixData(-1))
            frame.set_marker_set_data(MoCapData.MarkerSetData())
            return 0, frame
        if not ((major == 3) or (major == 4 and minor <= 2)):
            raise ValueError(f"Unsupported NatNet version: {major}.{minor}")
        data = bytes(data[:packet_size])
        offset = 0

        def integer():
            nonlocal offset
            (value,) = struct.unpack_from("<i", data, offset)
            offset += 4
            return value

        def skip(size):
            nonlocal offset
            if size < 0 or offset + size > len(data):
                raise ValueError("Truncated or invalid NatNet marker section")
            offset += size

        def count():
            value = integer()
            if not 0 <= value <= len(data):
                raise ValueError("Invalid NatNet marker count")
            return value

        frame = MoCapData.MoCapData()
        frame.set_prefix_data(MoCapData.FramePrefixData(integer()))
        markers = MoCapData.MarkerSetData()
        sets = count()
        sized_sections = major == 4 and minor >= 1
        if sized_sections:
            section_size = count()
            skip(section_size)
        else:
            for _ in range(sets):
                offset = data.index(b"\0", offset) + 1
                skip(count() * 12)
        others = count()
        if sized_sections:
            section_size = count()
            if section_size != others * 12:
                raise ValueError("Invalid NatNet unlabeled-marker section size")
        for _ in range(others):
            position = struct.unpack_from("<fff", data, offset)
            skip(12)
            markers.add_unlabeled_marker(position)
        frame.set_marker_set_data(markers)
        sample = (
            time.monotonic(),
            frame.prefix_data.frame_number,
            tuple(tuple(p) for p in markers.unlabeled_markers.marker_pos_list),
        )
        with self._marker_history_lock:
            self._marker_history.append(sample)
            self.marker_sample = sample
        return offset, frame
