

REFERENCE IMAGES FOR THE SMART WASTE SORTING ROBOTS

<p align="center">
  <img src="https://raw.githubusercontent.com/Stormy-101/Smart-waste-Sorting-/eda22e156f9b9edda55e98522ef9b434c9bbe7d2/Bi-pidel%20robot.jpeg" width="500" />
  <img src="https://raw.githubusercontent.com/Stormy-101/Smart-waste-Sorting-/64e4f09fb5b51b06a53803fb6d1f9d92d69cf1a9/Cleaner%20robot.jpeg" width="500" />
  <img src="https://raw.githubusercontent.com/Stormy-101/Smart-waste-Sorting-/0dd023a3649245294ec11b847e226930dc259294/Solar-Powered%20Robot%20Design.jpeg" width="220" />
  <img src="https://raw.githubusercontent.com/Stormy-101/Smart-waste-Sorting-/719b9e3e6ed6eeaa3e3a6f94c0794cad63162613/download%20%283%29.jpeg" width="500" />
</p>

THE ROBOT SHOULD BE CAPABLE OF:
1. Moving across rough terrain, grass, soil, and uneven surfaces.
2. Detecting litter using AI and computer vision.
3. Identifying different types of waste.
4. Picking up plastic bottles, cans, papers, and other litter.
5. Placing collected waste into an onboard storage bin.
6. Navigating autonomously while avoiding people, animals, and obstacles.
7. Returning to a designated collection point when its bin is full or battery is low.

MORE ROBOT FUNCTIONALITY

The robot also has two rear vacuums that suck dust particles as they sweep their path.

For the vacuum, I recommend:
Component	Purpose
5V/12V centrifugal blower	Creates suction
Logic-level MOSFET module	Controls blower power
Separate suitable battery/power supply	Powers the blower
Arduino Uno	Controls when suction starts
Filter	Protects the blower
Important: Don't power the blower directly from an Arduino pin or assume your rectangular 9V battery can supply enough current. Select the power supply based on the blower's voltage and current rating. Use a suitable driver, common ground and appropriate protection.

The Arduino can activate the blower when the robot starts collecting waste.

The first prototype will have:
- Two DC motors for movement.
- An ultrasonic sensor for obstacle detection.
- A servo motor for controlling the collection arm.
- An Arduino Uno R3 as the controller.
- An H-bridge motor driver.




![Smart Waste Sorting Project](https://github.com/Stormy-101/Smart-waste-Sorting-/blob/9e4ad991dc324bc204b6088d265a9d4be22dac06/Kimpex%20USA.jpg)
