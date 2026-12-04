"""Launch the installed cfclient with the NatNet motion-capture panel."""

import logging
from pathlib import Path

from PyQt6.QtCore import QSettings, Qt
from PyQt6.QtWidgets import QApplication, QDockWidget, QScrollArea

from .mocap_panel import MocapPanel
from .session_diagnostics import SessionDiagnostics

logger = logging.getLogger(__name__)


def main():
    log_dir = Path(__file__).resolve().parents[1] / "natnet_receiver" / "logs"
    diagnostics = SessionDiagnostics(log_dir)
    settings = QSettings("CrazyDrone", "MoCapSettings")
    import cfclient.ui.main as client_ui
    from cfclient.gui import main as client_main

    original_init = client_ui.MainUI.__init__
    original_close = client_ui.MainUI.closeEvent

    def close_with_mocap(window, event):
        if hasattr(window, "_mocap_panel"):
            window._mocap_panel.shutdown()
        original_close(window, event)

    def initialize_with_mocap(window, *args):
        original_init(window, *args)
        dock = QDockWidget("MoCap Settings", window)
        dock.setObjectName("mocap_position")
        panel = MocapPanel(
            window.cf, dock, diagnostics=diagnostics, settings=settings
        )
        scroll = QScrollArea(dock)
        scroll.setWidgetResizable(True)
        scroll.setWidget(panel)
        dock.setWidget(scroll)
        window.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
        window.menuView.addAction(dock.toggleViewAction())
        window._mocap_panel = panel
        if hasattr(window.cf, "console"):
            window.cf.console.receivedChar.add_callback(
                lambda text: logger.info("Drone console: %s", text.rstrip())
            )
        from cfclient.ui.tabs.FlightTab import FlightTab
        from .flight_control import MocapFlight

        for tab in window.loaded_tab_toolboxes.values():
            if isinstance(tab, FlightTab):
                panel.flight = MocapFlight(panel, tab)
                break
        QApplication.instance().aboutToQuit.connect(panel.shutdown)
        QApplication.instance().aboutToQuit.connect(diagnostics.close)

    client_ui.MainUI.__init__ = initialize_with_mocap
    client_ui.MainUI.closeEvent = close_with_mocap
    client_main()


if __name__ == "__main__":
    main()
