class Sensor:

    def __init__(self, radius=1): #define o raio de visão
        self.radius = radius

    def get_visible_offsets(self):
        offsets = []
        for y in range(-self.radius, self.radius + 1):
            for x in range(-self.radius, self.radius + 1):
                offsets.append((x, y))
        return offsets
