import gymnasium as gym
from gymnasium import spaces
from gymnasium.envs.registration import register
from enum import Enum
import numpy as np

register(
    id = 'aeroplane-boarding-v0',
    entry_point='aero_boarding:AirplaneEnv',
)

class PassengerStatus(Enum):
    MOVING = 0
    STALLED  = 1
    STOWING = 2
    SEATED = 3

    def __str__(self):
        match self:
            case PassengerStatus.MOVING:
                return "MOVING"
            case PassengerStatus.STALLED:
                return "STALLED"
            case PassengerStatus.STOWING:
                return "STOWING"
            case PassengerStatus.SEATED:
                return "SEATED"

class Passenger:
    def __init__(self, seat_num, row_num):
        self.seat_num = seat_num
        self.row_num = row_num
        self.is_holding_luggage = True
        self.status = PassengerStatus.MOVING

    def __str__(self):
        return f"P{self.seat_num:02d}"

class LobbyRow:
    def __init__(self, row_num, seats_per_row):
        self.row_num = row_num
        self.passengers = [Passenger(row_num * seats_per_row + i, row_num) for i in range(seats_per_row)]

class Lobby:
    def __init__(self, num_of_rows, seats_per_row):
        self.num_of_rows = num_of_rows
        self.seats_per_row = seats_per_row
        self.lobby_rows = [LobbyRow(row_num, self.seats_per_row) for row_num in range(self.num_of_rows)]
    
    def remove_passenger(self, row_num):
        passenger = self.lobby_rows[row_num].passengers.pop()
        return passenger

    def count_passenegers(self):
        count = 0 
        for row in self.lobby_rows:
            count += len(row.passengers)

        return count



class BoardingLine:
    def __init__(self, num_of_rows):
        self.num_of_rows = num_of_rows
        self.line = [None for i in range(num_of_rows)]

    def add_passenger(self, passenger):
        self.line.append(passenger)

    def is_onboarding(self):
        if (len(self.line) > 0 and not all(passenger is None for passenger in self.line)):
            return True
        
        return False

    def num_passenger_stalled(self):
        count = 0 
        for passenger in self.line:
            if passenger is not None and passenger.status == PassengerStatus.STALLED:
                count += 1
        
        return count

    def num_passengers_moving(self):
        count = 0 
        for passenger in self.line:
            if passenger is not None and passenger.status == PassengerStatus.MOVING:
                count += 1
        
        return count
    
    def move_forward(self):

        for i, passenger in enumerate(self.line):
            if passenger is None or i == 0 or passenger.status == PassengerStatus.STOWING:
                continue

            if (passenger.status == PassengerStatus.STALLED or passenger.status == PassengerStatus.MOVING) and self.line[i-1] is None:
                    passenger.status = PassengerStatus.MOVING
                    self.line[i-1] = passenger
                    self.line[i] = None
            else:
                    passenger.status = PassengerStatus.STALLED

        for i in range(len(self.line)-1, self.num_of_rows-1, -1):
            if self.line[i] is None:
                self.line.pop(i)

class Seat:
    def __init__(self, seat_num, row_num):
        self.seat_num = seat_num
        self.row_num = row_num
        self.passenger = None
    
    def seat_passenger(self, passenger: Passenger):
        assert self.seat_num == passenger.seat_num, "seat number does not match with passenger's seat number"

        if passenger.is_holding_luggage:
            passenger.status = PassengerStatus.STOWING
            passenger.is_holding_luggage = False
            return False
        else:
            self.passenger = passenger
            self.passenger.status = PassengerStatus.SEATED
            return True

    def __str__(self):
        if self.passenger is None:
            return f"S{self.seat_num:02d}"
        else :
            return f"P{self.seat_num:02d}"


class AirplaneRow:
    def __init__(self, row_num, seats_per_row):
        self.row_num = row_num
        self.seats = [Seat(row_num * seats_per_row + i, row_num) for i in range(seats_per_row)]

    def try_sit_passenger(self, passenger: Passenger):
        found_seats = list(filter(lambda seats: seats.seat_num == passenger.seat_num, self.seats))
        
        if found_seats:
            found_seats: Seat = found_seats[0]
            return found_seats.seat_passenger(passenger)

        return False

class AirplaneEnv(gym.Env):
    metadata = {'render_modes': ['human', 'terminal', 'rgb_array'], 'render_fps': 4}

    def __init__(self, render_mode= None, num_of_rows=3, seats_per_rows=5):
        
        self.seats_per_rows = seats_per_rows
        self.num_of_rows = num_of_rows
        self.num_of_seats = seats_per_rows * num_of_rows

        self.render_mode = render_mode

        # pygame rendering state (created lazily on first human render)
        self.window = None
        self.clock = None
        self.cell = 64          # pixel size of one seat/aisle cell
        self.pad = 28           # outer padding
        self.gap = 52           # gap between seat block and aisle

        # In rgb_array mode, every _move() appends its rendered frame here so a
        # recorder can capture intermediate moves (e.g. the final aisle drain
        # that happens inside a single step()).
        self.frame_buffer = []

        #reset the environment
        self.reset()

        #define the action spaces
        self.action_space = spaces.Discrete(self.num_of_rows)

        #define the observation spaces.
        #the observation space is used to validate the observation returned by reset() and step()
        self.observation_space = spaces.Box(
            low= -1,
            high= self.num_of_seats-1,
            shape=(self.num_of_seats * 2, ),
            dtype=np.int32
        )


    def reset(self, seed=None, options=None):
        super().reset(seed=seed) #gym requires this call to control this randomness and reproduce the same scenarios.
        self.airplane_rows = [AirplaneRow(row_num, self.seats_per_rows) for row_num in range(self.num_of_rows)]
        self.lobby = Lobby(self.num_of_rows, self.seats_per_rows)
        self.boarding_line = BoardingLine(self.num_of_rows)

        self.render()

        return self._get_observation(), {}

    def _get_observation(self):
        observation = []
        for passenger in self.boarding_line.line:

            if passenger is None:
                observation.append(-1)
                observation.append(-1)
            else:
                observation.append(passenger.seat_num)
                observation.append(passenger.status.value)

        for i in range(len(self.boarding_line.line), self.num_of_seats):
            observation.append(-1)
            observation.append(-1)

        return np.array(observation, dtype=np.int32)

    def step(self, row_num):
        assert row_num>=0 and row_num<self.num_of_rows, f"Invalid row number {row_num}"

        reward = 0

        passenger = self.lobby.remove_passenger(row_num)
        self.boarding_line.add_passenger(passenger)

        # If there are passengers in the lobby, move the line once
        if self.lobby.count_passenegers()>0:
            self._move()
            reward = self._calculate_reward()
        else:
            # No more passengers in the lobby, so no more actions to choose from, move the line until all passengers are seated
            while self.is_onboarding():
                self._move()
                reward += self._calculate_reward()

        if self.is_onboarding():
            terminated = False
        else:
            terminated = True

        # Gym requires returning the observation, reward, terminated, truncated, and info dictionary.
        return self._get_observation(), reward, terminated, False, {}

    def _calculate_reward(self):
        reward = -self.boarding_line.num_passenger_stalled() #+ self.boarding_line.num_passengers_moving()
        return reward

    def is_onboarding(self):
        # If there are passengers in the lobby or in the boarding line, return True
        if self.lobby.count_passenegers() > 0 or self.boarding_line.is_onboarding():
            return True

        return False

    def _move(self):

        for row_num, passenger in enumerate(self.boarding_line.line):
            if passenger is None:
                continue

            # If outside of airplane's aisle
            if row_num >= len(self.airplane_rows):
                break

            # Try to sit passenger, if successful, remove from line
            if self.airplane_rows[row_num].try_sit_passenger(passenger):
                self.boarding_line.line[row_num] = None

        # Move line forward
        self.boarding_line.move_forward()

        frame = self.render()
        # Capture every intermediate move for video recording.
        if self.render_mode == 'rgb_array' and frame is not None:
            self.frame_buffer.append(frame)

    def render(self):
        if self.render_mode is  None:
            return 
        
        if self.render_mode == 'terminal':
            self._render_terminal()
        elif self.render_mode == 'human':
            self._render_pygame()
        elif self.render_mode == 'rgb_array':
            return self._render_pygame()

    def _render_terminal(self):
            print("Seats".center(19) + " | Aisle Line")
            for row in self.airplane_rows:
                for seat in row.seats:
                    print(seat, end=" ")

                if row.row_num < len(self.boarding_line.line):
                    passenger = self.boarding_line.line[row.row_num]

                    status = "" if passenger is None else passenger.status

                    print(f"| {passenger} {status}", end=" ")

                print()

            print("\nLine entering plane:")
            for i in range(self.num_of_rows, len(self.boarding_line.line)):
                passenger = self.boarding_line.line[i]
                print(f"{passenger} {passenger.status}")

            print("\nLobby:")
            for row in self.lobby.lobby_rows:
                for passenger in row.passengers:
                    print(passenger, end=" ")

                if(len(row.passengers) > 0):
                    print()

            print("\n")

    # Status -> fill colour used by the pygame renderer
    _STATUS_COLORS = {
        PassengerStatus.MOVING:  (76, 175, 80),    # green
        PassengerStatus.STALLED: (229, 57, 53),     # red
        PassengerStatus.STOWING: (251, 192, 45),    # amber
        PassengerStatus.SEATED:  (66, 133, 244),    # blue
    }

    def _render_pygame(self):
        import pygame

        cell, pad, gap = self.cell, self.pad, self.gap

        # Horizontal layout (wide and short):
        #   - plane rows run left -> right (one column per row),
        #   - seats within a row stack vertically,
        #   - the aisle / boarding line is a horizontal strip BELOW the seats.
        # The aisle can be longer than num_of_rows (passengers queued outside),
        # so width is driven by whichever is longer.
        aisle_len = max(self.num_of_rows, len(self.boarding_line.line))
        seat_block_h = self.seats_per_rows * cell
        # Lobby sits below the aisle: column per plane row, waiting passengers
        # stacked downward. Height = the fullest lobby row (starts at seats_per_row).
        lobby_depth = max((len(r.passengers) for r in self.lobby.lobby_rows), default=0)
        lobby_block_h = lobby_depth * cell
        title_h = 26  # height reserved for each section title
        width = pad + aisle_len * cell + pad
        # title + seats + gap + title + aisle + gap + title + lobby + legend
        height = (pad + title_h + seat_block_h + gap
                  + title_h + cell + gap
                  + title_h + lobby_block_h + pad + 30)

        human = self.render_mode == 'human'

        if not pygame.get_init():
            pygame.init()
        if not pygame.font.get_init():
            pygame.font.init()

        if human:
            if self.window is None:
                pygame.display.set_caption("Airplane Boarding")
                self.window = pygame.display.set_mode((width, height))
                self.clock = pygame.time.Clock()
            elif self.window.get_size() != (width, height):
                self.window = pygame.display.set_mode((width, height))

            # Keep the OS from thinking the window is unresponsive.
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.close()
                    return

        # Draw everything onto an offscreen surface. In human mode it is then
        # blitted to the window; in rgb_array mode it is returned as a frame.
        surface = pygame.Surface((width, height))

        font = pygame.font.SysFont(None, int(cell * 0.38))
        title_font = pygame.font.SysFont(None, 24, bold=True)
        surface.fill((245, 245, 245))

        def draw_cell(px, py, color, label, text_color=(255, 255, 255)):
            rect = pygame.Rect(px, py, cell - 4, cell - 4)
            pygame.draw.rect(surface, color, rect, border_radius=6)
            pygame.draw.rect(surface, (120, 120, 120), rect, width=1, border_radius=6)
            if label:
                img = font.render(label, True, text_color)
                surface.blit(img, img.get_rect(center=rect.center))

        def draw_title(text, y):
            img = title_font.render(text, True, (33, 33, 33))
            surface.blit(img, (pad, y))

        # Seats as S01, S02...; passengers (assigned to those seats) as P01, P02...
        def seat_tag(n):
            return f"S{n + 1:02d}"

        def pax_tag(n):
            return f"P{n + 1:02d}"

        # --- Airplane Seats (top block): column per plane row, seats stacked.
        draw_title("Airplane Seats", pad)
        seats_y = pad + title_h
        for r, row in enumerate(self.airplane_rows):
            for c, seat in enumerate(row.seats):
                px = pad + r * cell
                py = seats_y + c * cell
                if seat.passenger is None:
                    draw_cell(px, py, (224, 224, 224), seat_tag(seat.seat_num), (90, 90, 90))
                else:
                    draw_cell(px, py, self._STATUS_COLORS[PassengerStatus.SEATED],
                              pax_tag(seat.passenger.seat_num))

        # --- Boarding Line (aisle): horizontal strip below the seats.
        aisle_title_y = seats_y + seat_block_h + gap - title_h
        draw_title("Boarding Line", aisle_title_y)
        aisle_y = aisle_title_y + title_h
        for i, passenger in enumerate(self.boarding_line.line):
            px = pad + i * cell
            if passenger is None:
                draw_cell(px, aisle_y, (235, 235, 235), "", (0, 0, 0))
            else:
                color = self._STATUS_COLORS[passenger.status]
                draw_cell(px, aisle_y, color, pax_tag(passenger.seat_num))

        # --- Lobby (waiting): passengers not yet in the aisle. Column per plane
        # row (aligned with the seats above), stacked downward. Muted grey.
        lobby_title_y = aisle_y + cell + gap - title_h
        draw_title("Lobby (waiting)", lobby_title_y)
        lobby_y = lobby_title_y + title_h
        for r, lobby_row in enumerate(self.lobby.lobby_rows):
            for d, passenger in enumerate(lobby_row.passengers):
                px = pad + r * cell
                py = lobby_y + d * cell
                draw_cell(px, py, (176, 190, 197), pax_tag(passenger.seat_num), (40, 40, 40))

        # Legend along the bottom.
        lx = pad
        ly = height - 30
        for status, color in self._STATUS_COLORS.items():
            pygame.draw.rect(surface, color, pygame.Rect(lx, ly, 14, 14), border_radius=3)
            img = font.render(str(status), True, (40, 40, 40))
            surface.blit(img, (lx + 20, ly))
            lx += 26 + img.get_width() + 14

        if human:
            self.window.blit(surface, (0, 0))
            pygame.display.flip()
            self.clock.tick(self.metadata['render_fps'])
            return

        # rgb_array: return frame as (H, W, 3) uint8
        import numpy as np
        return np.transpose(pygame.surfarray.array3d(surface), (1, 0, 2))

    def close(self):
        import pygame
        if pygame.get_init():
            pygame.display.quit()
            pygame.quit()
        self.window = None
        self.clock = None

    def action_masks(self) -> list[bool]:
        mask = []

        for row in self.lobby.lobby_rows:
            if len(row.passengers) == 0:
                mask.append(False)
            else:
                mask.append(True)

        return mask

def my_check_env():
    from gymnasium.utils.env_checker import check_env
    env = gym.make('aeroplane-boarding-v0', render_mode = None)
    check_env(env.unwrapped)

if __name__ == "__main__":
    # my_check_env()
    env = gym.make('aeroplane-boarding-v0', render_mode = "terminal")

    observation, _ = env.reset()
    terminated = False
    total_reward = 0
    step_count = 0

    while not terminated:
        # Choose random action
        action = env.action_space.sample()

        # Skip action if invalid
        masks = env.unwrapped.action_masks()
        if(masks[action]==False):
            continue

        # Perform action
        observation, reward, terminated, _, _ = env.step(action)
        total_reward += reward

        step_count+=1

        print(f"Step {step_count} Action: {action}")
        print(f"Observation: {observation}")
        print(f"Reward: {reward}\n")

    print(f"Total Reward: {total_reward}")

    


