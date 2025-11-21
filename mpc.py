import numpy as np
import matplotlib.pyplot as plt

class System:
    def __init__(self):
        self.delta_t = 0.1
        self.damping = 0.95  # Velocity damping factor (0.9-0.99)

        # 2D system: state = [x, y, vx, vy]
        # Position and velocity updates for both x and y
        self.A = np.array([
            [1, 0, self.delta_t, 0],           # x_new = x + vx*dt
            [0, 1, 0, self.delta_t],           # y_new = y + vy*dt
            [0, 0, self.damping, 0],                       # vx_new = vx (+ control)
            [0, 0, 0, self.damping]                        # vy_new = vy (+ control)
        ])
        
        # Control input affects acceleration (velocity change)
        self.B = np.array([
            [0, 0],                             # no direct effect on x
            [0, 0],                             # no direct effect on y
            [1, 0],                             # u_x affects vx
            [0, 1]                              # u_y affects vy
        ])
        
        # Control limits for [u_x, u_y]
        self.max_u = np.array([[20], [20]])
        self.min_u = np.array([[-20], [-20]])
        
        # State cost matrix (4x4 for state [x, y, vx, vy])
        self.R = np.array([
            [10, 0, 0, 0],
            [0, 10, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])
        
        # Control cost matrix (2x2 for control [u_x, u_y])
        self.Q = np.array([[1, 0], [0, 1]])
        
        self.gravity_points = [
            
            {'position': np.array([[-40], [40]]), 'strength': 10},
            {'position': np.array([[-20], [20]]), 'strength': 20},
          {'position': np.array([[0], [15]]), 'strength': -15 }
        ]
        
        # Noise for 4D state
        self.noise_mean = np.array([[0], [0], [0], [0]])
        self.noise_cov = np.array([
            [0.0, 0, 0, 0],
            [0, 0.0, 0, 0],
            [0, 0, 0.01, 0],
            [0, 0, 0, 0.01]
        ])

    def calculate_gravity_acceleration(self, state):
        """Calculate total gravitational acceleration from all gravity points"""
        acc_x = 0
        acc_y = 0
        
        for grav_point in self.gravity_points:
            # Calculate difference vector to gravity point
            diff = grav_point['position'] - state[:2]  # [dx, dy]
            
            # Distance squared
            r_squared = (diff.T @ diff)[0, 0]
            
            # Avoid division by zero
            if r_squared < 1e-6:
                r_squared = 1e-6
            
            # Gravitational force magnitude
            force = grav_point['strength'] / r_squared
            
            # Differences
            dif_x = diff[0, 0]
            dif_y = diff[1, 0]
            
            # Angle to gravity point
            theta = np.arctan2(dif_y, dif_x)
            
            # Acceleration components (accumulate from all points)
            acc_x += force * np.cos(theta)
            acc_y += force * np.sin(theta)
        
        return acc_x, acc_y
    
    def transform(self, state, u):       
        # Calculate total gravitational acceleration
        acc_x, acc_y = self.calculate_gravity_acceleration(state)
        
        # Gravity affects velocity components
        adjustment = np.array([[0], [0], [acc_x], [acc_y]])
        
        return self.A @ state + adjustment + self.B @ u
    
    def transform_w_noise(self, state, u):
         # Generate noise correctly for multivariate normal
        noise = np.random.multivariate_normal(
            self.noise_mean.flatten(), 
            self.noise_cov
        ).reshape(-1, 1)

        return self.transform(state, u)  + noise
    
    def stage_cost(self, state, u):
        return state.T @ self.R @ state + u.T @ self.Q @ u
    
    def terminal_cost(self, state):
        return state.T @ self.R @ state
    

    def generate_trajectory(self, original_state, horizon = 5):
        # monte carlo
        
        steps = 300
        
        min_cost = np.inf
        min_inputs = None

        for step in range(steps):
            cost = 0
            state = original_state
            
            # Generate random inputs for each step in the horizon
            inputs = []
            for _ in range(horizon):
                u = np.random.uniform(self.min_u, self.max_u, (2, 1))
                inputs.append(u)
            


            for i in range(horizon):
                cost += self.stage_cost(state, inputs[i])
                state = self.transform(state, inputs[i])
            
            cost += self.terminal_cost(state)
    
            if cost < min_cost:
                min_cost = cost
                min_inputs = inputs.copy()

        return min_inputs

    def generate_trajectory_cem(self, original_state, horizon=5, num_samples=100, num_elite=10, num_iterations=5):
        """Cross-Entropy Method for trajectory optimization"""
        
        # Initialize mean and std for control distribution
        mean = np.zeros((horizon, 2, 1))
        std = np.ones((horizon, 2, 1)) * 10  # Initial exploration
        
        for iteration in range(num_iterations):
            costs = []
            samples = []
            
            # Sample trajectories
            for _ in range(num_samples):
                state = original_state.copy()
                cost = 0
                inputs = []
                
                for h in range(horizon):
                    # Sample from current distribution and clip
                    u = np.random.normal(mean[h], std[h])
                    u = np.clip(u, self.min_u, self.max_u)
                    inputs.append(u)
                    
                    cost += self.stage_cost(state, u)
                    state = self.transform(state, u)
                
                cost += self.terminal_cost(state)
                costs.append(cost[0, 0])
                samples.append(inputs)
            
            # Select elite samples
            elite_indices = np.argsort(costs)[:num_elite]
            elite_samples = [samples[i] for i in elite_indices]
            
            # Update distribution
            for h in range(horizon):
                elite_controls = np.array([sample[h] for sample in elite_samples])
                mean[h] = np.mean(elite_controls, axis=0)
                std[h] = np.std(elite_controls, axis=0) + 1e-3  # Add small value to prevent collapse
        
        return [mean[h] for h in range(horizon)]


def generate_sigma_points(mean, cov):
        """Unscented transform sigma points"""
        n = len(mean)
        lambda_ = 3 - n
        
        sigma_points = [mean]
        
        # Cholesky decomposition
        L = np.linalg.cholesky((n + lambda_) * cov)
        
        for i in range(n):
            sigma_points.append(mean + L[:, i:i+1])
            sigma_points.append(mean - L[:, i:i+1])
        
        return sigma_points

if __name__ == "__main__":
    system = System()
    
    state_cov = np.array([[1, 0, 0, 0],
                          [0, 1, 0, 0],
                          [0, 0, 1, 0],
                          [0, 0, 0, 1]])
    
    state_mean  = np.array([[-30], [30], [0], [0]])
    
    

    steps = 50

    state = np.array([[-30],[30], [0],[0]])

    all_positions_x = [state[0,0]]
    all_positions_y = [state[1,0]]

    for i in range(steps):                
        inputs = system.generate_trajectory(state)
        
        all_positions_x.append(state[0,0])
        all_positions_y.append(state[1,0])
        
        sigma_points = generate_sigma_points(state_mean, state_cov)

        for u in inputs:
            state = system.transform_w_noise(state, u)
        # state = system.transform_w_noise(state, np.array([[0],[0]]))

            
        

    # Plot the trajectory
    plt.figure(figsize=(12, 10))
    
    # Plot the path
    plt.plot(all_positions_x, all_positions_y, 'b-', linewidth=2, label='Trajectory', alpha=0.7)
    
    # Plot start point
    plt.plot(all_positions_x[0], all_positions_y[0], 'go', markersize=15, label='Start', zorder=5)
    
    # Plot end point
    plt.plot(all_positions_x[-1], all_positions_y[-1], 'ro', markersize=15, label='End', zorder=5)
    
    # Plot all gravity points
    for i, grav_point in enumerate(system.gravity_points):
        pos = grav_point['position']
        strength = grav_point['strength']
        
        if strength > 0:
            marker = '*'
            color = 'gold'
            label = f'Attractive ({strength})'
        else:
            marker = 'X'
            color = 'red'
            label = f'Repulsive ({strength})'
        
        plt.plot(pos[0, 0], pos[1, 0], marker=marker, color=color, 
                markersize=20, label=label, markeredgecolor='black', 
                markeredgewidth=1.5, zorder=5)
        
        # Draw circle to show influence area
        circle = plt.Circle((pos[0, 0], pos[1, 0]), 
                           np.sqrt(strength)/2, 
                           color=color, fill=False, 
                           linestyle='--', alpha=0.3, linewidth=2)
        plt.gca().add_patch(circle)
    
    # Add arrows to show direction
    arrow_skip = max(1, len(all_positions_x) // 20)
    for i in range(0, len(all_positions_x)-1, arrow_skip):
        dx = all_positions_x[i+1] - all_positions_x[i]
        dy = all_positions_y[i+1] - all_positions_y[i]
        if abs(dx) > 1e-6 or abs(dy) > 1e-6:
            plt.arrow(all_positions_x[i], all_positions_y[i], dx, dy, 
                     head_width=0.15, head_length=0.15, fc='blue', ec='blue', alpha=0.3)
    
    plt.grid(True, alpha=0.3)
    plt.xlabel('X Position', fontsize=12)
    plt.ylabel('Y Position', fontsize=12)
    plt.title('2D Trajectory with Multiple Gravity Points', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10, loc='best')
    plt.axis('equal')
    plt.tight_layout()
    plt.show()
    
    # Print final state
    print(f"Final position: ({state[0, 0]:.2f}, {state[1, 0]:.2f})")
    print(f"Final velocity: ({state[2, 0]:.2f}, {state[3, 0]:.2f})")
        



