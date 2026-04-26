import numpy as np

from gym_pybullet_drones.envs.BaseRLAviary import BaseRLAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics, ActionType, ObservationType

class HoverAviary(BaseRLAviary):
    """Single agent RL problem: hover at position."""

    ################################################################################
    
    def __init__(self,
                 drone_model: DroneModel=DroneModel.CF2X,
                 initial_xyzs=None,
                 initial_rpys=None,
                 physics: Physics=Physics.PYB,
                 pyb_freq: int = 240,
                 ctrl_freq: int = 30,
                 gui=False,
                 record=False,
                 obs: ObservationType=ObservationType.KIN,
                 act: ActionType=ActionType.RPM
                 ):
        """Initialization of a single agent RL environment.

        Using the generic single agent RL superclass.

        Parameters
        ----------
        drone_model : DroneModel, optional
            The desired drone type (detailed in an .urdf file in folder `assets`).
        initial_xyzs: ndarray | None, optional
            (NUM_DRONES, 3)-shaped array containing the initial XYZ position of the drones.
        initial_rpys: ndarray | None, optional
            (NUM_DRONES, 3)-shaped array containing the initial orientations of the drones (in radians).
        physics : Physics, optional
            The desired implementation of PyBullet physics/custom dynamics.
        pyb_freq : int, optional
            The frequency at which PyBullet steps (a multiple of ctrl_freq).
        ctrl_freq : int, optional
            The frequency at which the environment steps.
        gui : bool, optional
            Whether to use PyBullet's GUI.
        record : bool, optional
            Whether to save a video of the simulation.
        obs : ObservationType, optional
            The type of observation space (kinematic information or vision)
        act : ActionType, optional
            The type of action space (1 or 3D; RPMS, thurst and torques, or waypoint with PID control)

        """
        self.TARGET_POS = np.array([0,0,1])
        self.EPISODE_LEN_SEC = 8
        super().__init__(drone_model=drone_model,
                         num_drones=1,
                         initial_xyzs=initial_xyzs,
                         initial_rpys=initial_rpys,
                         physics=physics,
                         pyb_freq=pyb_freq,
                         ctrl_freq=ctrl_freq,
                         gui=gui,
                         record=record,
                         obs=obs,
                         act=act
                         )

    ################################################################################
    
    def _computeReward(self):
        """仅基于高度 (Z) 和姿态 (Roll/Pitch) 计算奖励"""
        state = self._getDroneStateVector(0)
        
        # state[2] 是当前高度 Z。self.TARGET_POS[2] 是目标高度 (默认为 1.0)
        z_error = abs(self.TARGET_POS[2] - state[2])
        
        # state[7] 和 state[8] 是 Roll(横滚) 和 Pitch(俯仰) 角
        # 引入一个较小的惩罚项，鼓励无人机不要为了维持高度而剧烈摇晃
        tilt_penalty = abs(state[7]) + abs(state[8])
        
        # 奖励计算：Z 轴越接近目标奖励越高，倾角越大奖励略微降低
        ret = max(0, 2 - (z_error**4) - 0.2 * tilt_penalty)
        return ret

    ################################################################################
    
    def _computeTerminated(self):
        """仅判断 Z 轴是否达到目标高度"""
        state = self._getDroneStateVector(0)
        
        # 如果当前高度与目标高度差距极小，视为成功
        if abs(self.TARGET_POS[2] - state[2]) < .0001:
            return True
        else:
            return False
        
    ################################################################################
    
    def _computeTruncated(self):
        """移除 X 和 Y 的越界判定，允许水平漂移"""
        state = self._getDroneStateVector(0)
        
        # 仅当高度过高 (Z > 2.0)、坠地 (Z < 0.05) 或倾角过大时截断回合
        if (state[2] > 2.0 or state[2] < 0.05 
             or abs(state[7]) > .4 or abs(state[8]) > .4 
        ):
            return True
            
        if self.step_counter/self.PYB_FREQ > self.EPISODE_LEN_SEC:
            return True
        else:
            return False

    ################################################################################
    
    def _computeInfo(self):
        """Computes the current info dict(s).

        Unused.

        Returns
        -------
        dict[str, int]
            Dummy value.

        """
        return {"answer": 42} #### Calculated by the Deep Thought supercomputer in 7.5M years
