#!/usr/bin/env python3
"""Display raw Motive marker coordinates; never connects to a Crazyflie."""

import argparse
import socket
import sys
import time

from natnet_receiver.marker_receiver import MarkerClient


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True, help="Motive server IP address")
    parser.add_argument("--local", required=True, help="Local interface IP address")
    parser.add_argument(
        "--multicast",
        action="store_true",
        help="Receive Motive's multicast stream instead of unicast",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=0,
        help="Seconds to run; default runs until Ctrl+C",
    )
    args = parser.parse_args()
    client = MarkerClient()
    client.set_server_address(args.server)
    client.set_client_address(args.local)
    client.set_use_multicast(args.multicast)
    client.set_print_level(0)
    mode = "multicast" if args.multicast else "unicast"
    print(f"NatNet {mode}: Motive {args.server}, local {args.local}", flush=True)
    started = time.monotonic()
    last_frame = None
    last_received = started
    next_status = started + 5
    received = 0
    announced = False
    try:
        if not client.run():
            return 1
        while not args.duration or time.monotonic() - started < args.duration:
            now = time.monotonic()
            if client.connected() and not announced:
                print(
                    f"Connected: {client.get_application_name()} "
                    f"{client.get_server_version()}, "
                    f"NatNet {client.get_nat_net_requested_version()}",
                    flush=True,
                )
                announced = True
            frame = client.mocap_data
            if frame is not None and frame.prefix_data.frame_number != last_frame:
                last_frame = frame.prefix_data.frame_number
                last_received = now
                received += 1
                points = frame.marker_set_data.unlabeled_markers.marker_pos_list
                print(
                    f"Frame {last_frame}: {len(points)} unlabeled marker(s)",
                    flush=True,
                )
                for index, (x, y, z) in enumerate(points):
                    print(f"  [{index}] x={x:.5f} y={y:.5f} z={z:.5f}", flush=True)
                if len(points) != 1:
                    print(
                        "  No unique single marker: no marker selected.", flush=True
                    )
            if now >= next_status:
                if now - last_received >= 5:
                    print(
                        "No recent frames. Check Motive streaming, interface, "
                        "Unicast mode, and firewall.",
                        flush=True,
                    )
                next_status = now + 5
            if client.data_thread and not client.data_thread.is_alive():
                print(
                    "Data receiver stopped. Check the traceback and Motive/NatNet "
                    "version compatibility.",
                    file=sys.stderr,
                )
                return 1
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("\nStopping receiver.", flush=True)
    finally:
        if client.command_socket is not None and client.data_socket is not None:
            # The upstream data thread blocks in recvfrom indefinitely when idle.
            # Wake it before joining so timed checks and Ctrl+C can exit.
            client.stop_threads = True
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as wake:
                wake.sendto(b"", (args.local, client.data_socket.getsockname()[1]))
            client.shutdown()
    print(f"Displayed {received} frame(s).", flush=True)
    return 0 if received else 2


if __name__ == "__main__":
    raise SystemExit(main())
