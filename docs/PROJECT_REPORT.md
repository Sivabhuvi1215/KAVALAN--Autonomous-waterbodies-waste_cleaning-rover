# Hydro-Nav: Autonomous Lake and Water Surface Cleaning Boat

## Project Recognition and Journey

This project was developed as part of Niral Thiruvizha 3.0 under Naan Mudhalvan, a Government of Tamil Nadu initiative. Out of thousands of student ideas across the state, our project was shortlisted into the Top 500 teams. With a development grant of Rs. 15,000 provided through the program, we built and tested our working prototype. We then attended the Regional Round, where our demonstration and system design earned us a spot in the Top 100 teams, leading to our presentation at the Final Review.

---

## 1. Introduction and Problem Statement

Lakes, ponds, canals, and coastal waters often collect large amounts of floating plastic bottles, wrappers, and surface waste. Cleaning these water bodies manually takes a lot of time, requires heavy labor, and puts workers at risk in polluted or deep water. On the other hand, large commercial cleaning machines are very expensive and cannot easily reach smaller local ponds or narrow water channels.

Our goal with Hydro-Nav is to build an affordable, easy-to-use, self-driving water cleaning boat. The boat finds floating waste using a camera, steers around obstacles on its own, cleans a selected water area in an organized pattern, and saves photo proof of the cleaned area.

---

## 2. What the Project Does

Hydro-Nav works as a smart, semi-automated cleaning system that needs very little human effort once a mission begins. Its main jobs are:

1. Area Selection and Path Planning:
   The operator opens the Boat Control Screen on a laptop, draws an outline around the polluted water area on a simple map, and clicks start. The system automatically divides that area into a neat back-and-forth cleaning path so no part of the water is missed.

2. Automatic Waste and Obstacle Recognition:
   A camera mounted on the boat sends live video to the laptop controller. An Artificial Intelligence vision model watches the water in real time and tells the difference between floating plastic waste (which should be collected) and larger obstacles like rocks, poles, or walls (which must be avoided).

3. Safe Steering and Obstacle Avoidance:
   Whenever the boat spots an obstacle ahead, it stops, double-checks the video over multiple frames to avoid false alarms from sunlight or ripples, marks that obstacle on the map, and plans a smooth curved detour around it before returning to its cleaning path.

4. Post-Cleaning Check and Return to Base:
   After finishing the main cleaning sweep, the boat does a quick follow-up check over the area to confirm that waste spots are clear. Once the job is done, or if the operator clicks Return to Dock, the boat turns back and drives safely to its starting dock.

5. Photo Proof and Automatic Reports:
   Whenever the boat finds a heavy waste spot, it takes a Before photo. After cleaning, it takes an After photo at the same spot and joins both images side by side. It also lets the operator mark oil or sludge spots on the map and can send an automatic summary email with photos when the boat returns to the dock.

---

## 3. Main Parts of the System

Instead of putting heavy and expensive computers inside the water-facing boat, Hydro-Nav splits the work into three simple connected parts:

1. Boat Control and Monitoring Screen (Operator Interface):
   This is the web screen used by the operator. It shows the map of the water body, the boat's live position and direction, the live camera feed, detected waste or obstacle alerts, how much of the area has been cleaned, and a history of past cleaning trips with saved photos.

2. Main Laptop Controller (The Brain):
   A laptop connects wirelessly to the boat and runs the smart decision-making software. It receives video from the camera, runs the optimized vision model to detect trash and obstacles, checks the boat's direction, and sends simple movement instructions to the boat.

3. Onboard Boat Hardware Unit (The Body):
   Inside the boat, a small microcontroller receives movement instructions over Wi-Fi and controls the left and right motors. It uses an onboard direction sensor to keep track of which way the boat is facing and sends regular status updates back to the laptop. If the Wi-Fi signal ever drops, the boat automatically stops its motors for safety.

---

## 4. How the System Works Step by Step

Step 1: Setup and Area Marking
The operator turns on the boat, connects the camera stream, and opens the Control Screen. On the map, the operator draws the boundary of the lake section to be cleaned. The software automatically creates a clean row-by-row route inside that boundary.

Step 2: Starting the Cleaning Trip
When the operator presses Start Mission, the map route is sent to the Main Laptop Controller. The controller opens the camera feed, loads the optimized object detection model, and prepares a new folder to save mission photos.

Step 3: Turn First, Then Move Forward
To keep the boat on track, it never moves blindly. For every target point along the path, the controller checks the boat's current facing angle from the direction sensor. If the boat is facing the wrong way, it sends small left or right turning pulses until the front of the boat points straight toward the target.

Step 4: Pause-and-Check Safety Method
Before moving forward, the boat briefly pauses so the water and camera image settle. The vision software inspects the center water zone directly in front of the boat:
- If the path is clear, the boat moves forward for one controlled step and waits for the boat unit to confirm the step is finished.
- If floating plastic waste is spotted, the boat records a Before photo of the location and continues forward to collect it.
- If a solid obstacle is spotted, the boat stops and checks 15 camera frames in a row. If the obstacle is confirmed, the boat saves its location on the map, takes a photo, and adds a curved three-point detour around it.

Step 5: Learning and Remembering Hazards
Once an obstacle is spotted and mapped, the boat remembers its location. If the boat approaches that same spot later in the trip, it steers around it early without having to stop right in front of it again.

Step 6: Follow-Up Verification and Docking
After completing the cleaning rows, the boat runs a quick check pass across the area. At spots where Before photos were taken earlier, it checks that the waste is gone and captures an After photo, combining them into a single comparison image. Finally, the boat returns to the dock, saves the trip summary and area coverage percentage, and optionally emails the report with attached proof photos.

---

## 5. Key Strengths and Benefits

- Low Cost and Easy to Build: Built within a Rs. 15,000 prototype grant using widely available electronics, standard motors, and a phone or IP camera.
- Fast Computer Vision: Uses an optimized detection model format so the laptop can inspect camera frames smoothly without needing expensive graphics hardware.
- Built-In Safety: Stops motors automatically if the camera goes offline, if an obstacle blocks the path, or if wireless communication disconnects.
- Clear Accountability: Automatically creates side-by-side Before and After photo evidence and tracks the exact percentage of the water area cleaned.

---

## 6. Testing and Future Scope

During development, we tested the complete system in hardware-in-the-loop dry-floor trials. We verified the wireless connection between the control screen, laptop controller, and boat microcontroller, along with route following, obstacle detouring, and before-and-after photo saving.

For future deployment in real lakes and rivers, the next steps include waterproofing the hull with marine-grade thrusters, adding water-quality sensors such as pH and turbidity meters, adding GPS for larger open-water tracking, and training the vision model further on real sunlit and wavy water surfaces.
