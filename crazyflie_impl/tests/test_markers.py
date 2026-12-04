import struct
import unittest
from unittest.mock import patch

from natnet_receiver import marker_receiver as module


class MarkerDecoderTests(unittest.TestCase):
    def test_high_rate_receiver_does_not_format_unused_marker_strings(self):
        client = module.MarkerClient()
        client.get_major = lambda: 4
        client.get_minor = lambda: 2
        payload = struct.pack("<iiiii3f", 123, 0, 0, 1, 12, 1, 2, 3)
        packet = struct.pack("<HH", 7, len(payload)) + payload
        with patch.object(
            module.MoCapData.MoCapData,
            "get_as_string",
            side_effect=AssertionError("formatting"),
        ):
            result = client._NatNetClient__process_message(packet, 0)
        self.assertEqual(result, 7)
        self.assertEqual(client.marker_sample[2], ((1.0, 2.0, 3.0),))

    def test_decoder_retains_thread_safe_ordered_history(self):
        client = module.MarkerClient()
        for frame in (12, 13):
            payload = struct.pack("<iii3f", frame, 0, 1, 1, 2, 3)
            client._NatNetClient__unpack_mocap_data(payload, len(payload), 3, 1)
        samples = client.marker_samples_after(None)
        self.assertEqual([s[1] for s in samples], [12, 13])
        self.assertEqual(client.marker_samples_after(samples[0][0]), (samples[1],))
        self.assertEqual(client.marker_sample, samples[-1])

    def decode(self, payload, version):
        client = module.MarkerClient()
        return client._NatNetClient__unpack_mocap_data(
            payload, len(payload), *version
        )[1]

    def test_v42_marker_with_named_set(self):
        named = b"body\0" + struct.pack("<i3f", 1, 9, 8, 7)
        payload = (
            struct.pack("<iii", 123, 1, len(named))
            + named
            + struct.pack("<ii3f", 1, 12, 1.25, 2.5, 3.75)
        )
        frame = self.decode(payload, (4, 2))
        self.assertEqual(frame.prefix_data.frame_number, 123)
        self.assertEqual(
            frame.marker_set_data.unlabeled_markers.marker_pos_list,
            [(1.25, 2.5, 3.75)],
        )

    def test_v31_marker(self):
        payload = struct.pack("<iii3f", 12, 0, 1, 1, 2, 3)
        frame = self.decode(payload, (3, 1))
        self.assertEqual(frame.marker_set_data.get_unlabeled_marker_count(), 1)

    def test_truncated_section_rejected(self):
        with self.assertRaises((ValueError, struct.error)):
            self.decode(struct.pack("<iiiii", 1, 0, 0, 1, 12), (4, 2))

    def test_bad_size_rejected(self):
        with self.assertRaises(ValueError):
            self.decode(struct.pack("<iiiii3f", 1, 0, 0, 1, 0, 1, 2, 3), (4, 2))


if __name__ == "__main__":
    unittest.main()
