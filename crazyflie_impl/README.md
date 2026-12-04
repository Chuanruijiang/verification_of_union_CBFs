# NatNet and Crazyflie-MoCap client

## Setup

The main union CBF verification code and this Crazyflie example share the repository's root
`venv/`. We can configure the required environments using one editable installation. 

From the repository root, create a
Python 3.11 environment if needed, then activate it and install the required the packages for union_cbf vericiation and `crazyflie` extra for the client.

```sh
python3.11 -m venv venv
source venv/bin/activate
python -m pip install -e '.[crazyflie]'
```

Start the MoCap client from the repository root.

```sh
./crazyflie_impl/mocap_client/run_client.sh
```

Different from the crazyflie's OEM cfclient, this modified client adds a scrollable **MoCap Settings** panel to the installed cfclient and shares its radio connection. When the launcher above starts the client, the MoCap Setting menu appears automatically. The user can use the "**x**" on the top-right of the menu to close it, and then go to "**View**" drop-list of the cfclient to pull-up the MoCap Settings panel again. 

## OEM Cfclient & MoCap Client
The major difference between the OEM Cfclient and the MoCap client is the positional sensing data type for the drone. The OEM requires the positional sensing data $(p_x, p_y, p_z)$ from "**Flow Deck**", which is an optional onboard localization sensor for the drone. Without this localization module, the OEM cfclient always disables the command control section in the client. 

The MoCap Client, on the other hand, uses a **NatNet receiver** to collect the broadcasted potional $(p_x, p_y, p_z)$ sensing data from a **motion capture system**. For a motion capture system, the sent data is usually the positions of the reflective markers. Since the crazyflie drone already has an onboard IMU to estimate the orientation, then it is just the position of the drone's center of gravity that we need to know to take off. Hence, in the motion capture set up, only one marker on the drone is enough. 

Note: The motion capture system and the client laptop/server should be in the same WIFI network. 

The following sections show how to use the MoCap Settings Panel. 

## NatNet Receiver

### How to use:
This is the first section of the MoCap Settings Menu. It sets the motion capture system's IP address and the client laptop's IP address and shows the marker coordinates sent from the motion capture system. 

1. **Motive IP** is the IP address of the motion capture system.
2. **Local interface IP** is the IP address of the client laptop.
3. **Unicast/Multicast** depends on the cast type of the motion capture system. 
4. By clicking the button "**Start MoCap Reception**", the detected markers' coordinates will be shown in the potion sync section below. 

If the markers' coordinates didn't show up, we can check the IPs, motion capture system's cast type, and whether the motion capture system is sending out the labeled/unlabeled markers, these settings should be checked within the motion captures App. 

### More Details:
For the MoCap client, the default NatNet command and data ports are 1510 and 1511. The client remembers both IP addresses, the cast type, and the marker index even if we closed the client and launch again. 

From the repository root, we can also run the standalone viewer to display raw motion captured coordinates. Substitute the addresses for `MOTIVE_IP` and `LOCAL_IP`.

```sh
./crazyflie_impl/natnet_receiver/run_show_marker.sh \
  --server MOTIVE_IP --local LOCAL_IP --multicast
```

The viewer defaults to unicast. Use `--multicast` when the coordinate streaming mode is multicast.

## Position Sync
### How to use:
1. Connect the drone through the crazyradio link.
2. After clicking **Start MoCap Reception**, the coordinates should show up. Choose the drone marker initial list index. Index 0 is appropriate only when it is the sole marker or has been identified.
3. Place the drone level at its resting location with thrust at zero and its
   nose pointed along Motive +X. Click **Set Selected Marker as Origin**
   to capture the origin, initialize the estimator, and start feeding the XYZ positional coordinates.
   The button becomes **Stop XYZ Feed** during initialization and streaming.
4. Compare **Drone received XYZ** and **Drone estimated XYZ** while moving it
   by hand. Lifting must increase Z. Estimator should report 2 (Kalman).

### More Details:
Motive coordinates are meters with Y-up. Conversion is
`(X-Xorigin, -(Z-Zorigin), Y-Yorigin)`. The selected resting marker position
becomes the origin. Initialization selects Kalman, zeros initial XYZ/yaw,
and pulses resetEstimation. No marker offset or attitude compensation is applied.
The nose must point along mocap system's +X direction when initializing yaw to zero.

The XYZ position will stop feeding if:

1. The the NatNet receives the coordinate data with latency larger than 200 ms 

2. Missing/ambiguous marker

3. Overflow that prevents continuity still stops forwarding. 

## Command Control

### How to use:

1. After verifying XYZ and yaw, check **Enable Command Flight**.
The original command control panel of the client should then be enabled.

2. **Take off** targets 0.30 m above the calibrated resting origin over 2 seconds. Then we can test whether the drone flies normally by clicking buttons on the original command control panel. 

3. When the drone took off from the origin and hovering, we can click "**Horizon_Vel_CMD**" button to start the switching CBF-QP experiment, which we will talk more in the next section.


### More Details:
Starting height must be within 0.10 m of the calibrated floor and yaw within
15 degrees of zero. Takeoff holds the current X/Y position; returning to the
original X/Y location after an ordinary landing is not required. A rejected
height or heading check preserves the XYZ feed and flight permission. Land descends to origin height at approximately 0.20 m/s, then sends
a motor-stop command. Repeated Land clicks do not restart the landing timer.

Normal landing completion keeps XYZ streaming and retains command permission.
Controls can become ready again after feedback settles and firmware allows it.
No origin selection or estimator reset is needed for an ordinary landing.

If tracking really stopped while on the ground:

1. Make the correct marker visible again and identify its current list index.
2. Return the drone within 10 cm of its original resting point, nose along
   Motive +X, with thrust at zero.
3. Click **Resume XYZ at Rest (Keep Origin)**. This explicitly re-selects the
   marker and resumes measurements without redefining origin or resetting EKF.
4. Verify feedback and re-enable command flight if an abort cleared permission.

Resume requires estimator 2, the same connection and saved calibration, fresh
unambiguous marker data, and no active flight. Disconnecting the drone or stopping
NatNet reception clears the saved origin and requires full initialization.
The **Last feed stop** line retains the original failure reason.

Tracking/feedback failure during commanded flight sends a motor-stop command;
this causes a drop, not a controlled landing. **Stop Motors** sends an emergency
stop and may require rebooting. Radio loss or a blocked/crashed host can prevent
delivery. Buffered tracking prevents false GUI-processing gaps. Position transmissions and
command-flight radio operations use a worker to keep driver backpressure off the
GUI thread; this is not a hardware watchdog or a guarantee of radio delivery.




## Horizon_Vel_CMD velocity experiment

After taking off, by clicking the "**Horizon_Vel_CMD**" button, we will start the hardware implementation of the single integrator numerical example showed in Section VI-A of the published paper. 

During this experiment, we are using the **original under layer** controller of the crazyflie drone to keep track of velocity commands in Vx and Vy domain. The CBF-QP with a nominal controller of a single integrator is the **upper layer** controller for the drone.

- `switching_cbf_qp/single_integrator_controller.py` defines this upper layer controller. 

- `cbf_filters.py` defines the tested CBF-QPs and the linear barriers.

- `nominal_controller.py` defines the nominal controller that used in the CBF-QP. 

- `mocap_client/flight_control.py` line 27-43 decides which CBF-QP to test when clicking "Horizon_Vel_CMD" botton. If the `cbf_filter=None`, then the drone will only use the nominal controller (P-controller).

Note: The sticking point showed in the Figure 1(b) of the paper does not always happens in the real life. However, when taking off and run the BNCBF or CompCBF, a temporary sticking behavior can be observed. The drone can finally reach the goal since real drones fly with disturbances. When the disturbance pushed the drone off the sticking point, the CBF_filter can still drives the system to the goal point. On the other hand, the switching CBF_filter, no matter switching policy 1 or 2, never have the sticking behavior. These videos shows the comparison between BNCBF, CompCBF and switching CBF with switching policy I and II.


https://github.com/user-attachments/assets/f70fb4dc-bb9d-4582-afa9-7dca6a8e7026



https://github.com/user-attachments/assets/fb3ed6d7-289f-47bc-bf59-747cbf7b0226



https://github.com/user-attachments/assets/488e15ba-4c90-4d0c-96e4-fd1eb4d9147f



https://github.com/user-attachments/assets/82141ad9-f6e6-4c09-8be8-a90885d2271d






## Folder contents

- `switching_cbf_qp/` contains the nominal controllers, barrier filters, and offline simulation.
- `natnet_receiver/` receives marker frames and provides the standalone coordinate viewer.
- `mocap_client/` integrates motion capture, tracking, and flight control with the Crazyflie client.
- `utils/` provides the shared numerical projection helpers.
- `tests/` contains the regression suite.

Both launchers use the repository-root `venv/`. Saved sessions are in
`natnet_receiver/logs/`.



