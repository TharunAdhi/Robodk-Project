from helpers_sim import *
import numpy as np
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------------------------------------------------------------------------------------
# ----------------------------------------------------------------------------------------------------------------------------------------------------------

if __name__=="__main__": 

    robot = NiryoRobot()
    robot.open_gripper()

    initial_pose = robot.get_target_pose('Initial Pose')
    observation_pose = robot.get_target_pose('Observation Pose')
    approach_pose = robot.get_target_pose('Approach Pick Pose')
    red_place_pose = robot.get_target_pose('Red Place Pose')
    green_place_pose = robot.get_target_pose('Green Place Pose')
    blue_place_pose = robot.get_target_pose('Blue Place Pose')

    joint_history = []

    # 1) Move to Initial Pose using joint angles
    q_initial = robot.get_target_joints('Initial Pose')
    robot.move_joints(q_initial)
    joint_history.append(robot.get_joints())

    # 2) Calculate IK for Observation Pose and move there
    q_observation = robot.inverse_kinematics(observation_pose)
    print("Observation Pose joint angles:")
    print(q_observation)

    robot.move_joints(q_observation)
    joint_history.append(robot.get_joints())

    # 3) Compute Jacobian at Observation Pose
    J_observation = robot.jacobian_matrix(q_observation)
    print("Jacobian at Observation Pose:")
    print(J_observation)

    # 4) Sort all 6 parts
    for i in range(6):
        print(f"\nProcessing part {i+1}")

        robot.put_on_conveyor()
        robot.run_conveyor()

        while not robot.detect_part():
            robot.wait(0.05)

        robot.stop_conveyor()
        robot.wait(0.5)

        robot.move_joints(q_observation)
        joint_history.append(robot.get_joints())

        color, pick_pose = robot.get_color_and_pose()
        print("Detected color:", color)
        print("Detected pick pose:", pick_pose)

        # Approach above detected object
        pick_approach_pose = pick_pose.copy()
        pick_approach_pose[2] = approach_pose[2]
        pick_approach_pose[3] = approach_pose[3]
        pick_approach_pose[4] = approach_pose[4]
        pick_approach_pose[5] = approach_pose[5]

        robot.move_pose(pick_approach_pose)
        joint_history.append(robot.get_joints())

        # Move down to pick
        robot.move_pose(pick_pose)
        joint_history.append(robot.get_joints())

        robot.close_gripper()
        robot.wait(0.5)

        # Move back up
        robot.move_pose(pick_approach_pose)
        joint_history.append(robot.get_joints())

        # Choose correct place pose
        if color == "RED":
            place_pose = red_place_pose.copy()
        elif color == "GREEN":
            place_pose = green_place_pose.copy()
        elif color == "BLUE":
            place_pose = blue_place_pose.copy()
        else:
            print("Unknown color detected, skipping...")
            continue

        # Approach above place pose
        place_approach_pose = place_pose.copy()
        place_approach_pose[2] = approach_pose[2]
        place_approach_pose[3] = approach_pose[3]
        place_approach_pose[4] = approach_pose[4]
        place_approach_pose[5] = approach_pose[5]

        robot.move_pose(place_approach_pose)
        joint_history.append(robot.get_joints())

        # Move down to place
        robot.move_pose(place_pose)
        joint_history.append(robot.get_joints())

        robot.open_gripper()
        robot.wait(0.5)

        # Move back up
        robot.move_pose(place_approach_pose)
        joint_history.append(robot.get_joints())

        # Return to observation pose
        robot.move_joints(q_observation)
        joint_history.append(robot.get_joints())

    # 5) Return to Initial Pose
    robot.move_joints(q_initial)
    joint_history.append(robot.get_joints())

    # 6) Plot joint trajectory
    joint_history = np.array(joint_history)

    plt.figure(figsize=(10, 6))
    for j in range(joint_history.shape[1]):
        plt.plot(joint_history[:, j], label=f'Joint {j+1}')

    plt.xlabel('Trajectory Step')
    plt.ylabel('Joint Angle (deg)')
    plt.title('Joint Trajectory from Initial Pose back to Initial Pose')
    plt.legend()
    plt.grid(True)
    plt.show()

    robot.close_connection()