"""Lightweight dimensioned tool drawings. Uses Qt only, without an OpenGL context."""
import math

from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PyQt5.QtWidgets import QWidget


BLUE = QColor('#2563a8')
ORANGE = QColor('#b85d0b')
INK = QColor('#243447')


class ToolDrawing(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.kind, self.nominal, self.training = 'box', None, None
        self.error = ''
        self.setMinimumSize(540, 360)

    def set_profile(self, kind, nominal, training=None, error=''):
        self.kind, self.nominal, self.training, self.error = kind, nominal, training, error
        self.update()

    def _text(self, painter, point, text, color=INK):
        painter.setPen(color)
        rect = painter.fontMetrics().boundingRect(text)
        rect = QRectF(point.x()-rect.width()/2-3, point.y()-rect.height()/2-2,
                      rect.width()+6, rect.height()+4)
        painter.fillRect(rect, QColor(255, 255, 255, 235))
        painter.drawText(rect, Qt.AlignCenter, text)

    def _dimension(self, p, a, b, text, offset):
        c, d = a+offset, b+offset
        p.setPen(QPen(QColor('#64748b'), 1))
        p.drawLine(a, c); p.drawLine(b, d); p.drawLine(c, d)
        dx, dy = d.x()-c.x(), d.y()-c.y()
        length = math.hypot(dx, dy)
        if length:
            along = QPointF(dx/length*5, dy/length*5)
            across = QPointF(-dy/length*3, dx/length*3)
            for point, sign in ((c, 1), (d, -1)):
                p.drawLine(point, point+along*sign+across)
                p.drawLine(point, point+along*sign-across)
        self._text(p, (c+d)/2, text)

    def _panel(self, p, rect, title):
        p.setPen(QPen(QColor('#d8e1ec'), 1)); p.setBrush(QColor('#ffffff'))
        p.drawRoundedRect(rect, 7, 7)
        p.setPen(INK)
        p.drawText(rect.adjusted(12, 8, -8, -8), Qt.AlignLeft | Qt.AlignTop, title)
        return rect.adjusted(48, 44, -52, -42)

    def _mapping(self, rect, points):
        xs = [v[0] for v in points]+[0.]; ys = [v[1] for v in points]+[0.]
        xmin, xmax, ymin, ymax = min(xs), max(xs), min(ys), max(ys)
        scale = min(rect.width()/max(xmax-xmin, .1), rect.height()/max(ymax-ymin, .1))*.85
        cx, cy = (xmin+xmax)/2, (ymin+ymax)/2
        return lambda x, y: QPointF(rect.center().x()+(x-cx)*scale, rect.center().y()-(y-cy)*scale)

    def _origin(self, p, point, label='Tip / 0'):
        p.setPen(QPen(QColor('#d43d3d'), 1.5))
        p.drawLine(point+QPointF(-4, 0), point+QPointF(4, 0))
        p.drawLine(point+QPointF(0, -4), point+QPointF(0, 4))
        self._text(p, point+QPointF(0, 15), label, QColor('#b12b2b'))

    def _box_view(self, p, rect, title, horizontal, vertical, training=False):
        plot = self._panel(p, rect, title)
        lo, hi = horizontal; bottom, top = vertical
        f = self._mapping(plot, [(lo, bottom), (hi, top)])
        p.setPen(QPen(BLUE, 1.7)); p.setBrush(QColor(37, 99, 168, 30))
        p.drawRect(QRectF(f(lo, top), f(hi, bottom)))
        if training and self.training is not None:
            height = self.training[0]['y_value']
            p.setPen(QPen(ORANGE, 1.6, Qt.DashLine))
            p.drawLine(f(lo, height), f(hi, height))
            self._text(p, QPointF(rect.center().x(), rect.bottom()-16),
                       f'Training underside {height:g} mm', ORANGE)
        else:
            self._text(p, QPointF(rect.center().x(), rect.bottom()-16),
                       f'Centre ({(lo+hi)/2:g}, {(bottom+top)/2:g}) mm')
        self._dimension(p, f(lo, top), f(hi, top), f'{hi-lo:g} mm', QPointF(0, -18))
        self._dimension(p, f(hi, bottom), f(hi, top), f'{top-bottom:g}', QPointF(23, 0))
        p.setPen(QPen(QColor('#9aaabc'), 1, Qt.DotLine)); p.drawLine(f(lo, 0), f(hi, 0))
        self._origin(p, f(0, 0))

    def _box_iso(self, p, rect):
        plot = self._panel(p, rect, 'Isometric · local U / V / H')
        b = self.nominal
        project = lambda u, v, h: (u*.82-v*.57, h+u*.26+v*.38)
        vertices = [(u, v, h) for h in (b['tool_y_min'], b['tool_y_max'])
                    for v in (b['tool_z_min'], b['tool_z_max']) for u in (b['tool_x_min'], b['tool_x_max'])]
        f = self._mapping(plot, [project(*v) for v in vertices]+[(0, 0)])
        point = lambda v: f(*project(*v))
        p.setPen(QPen(BLUE, 1.5)); p.setBrush(QColor(37, 99, 168, 22))
        for ids in ((0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (1, 3, 7, 5), (3, 2, 6, 7), (2, 0, 4, 6)):
            p.drawPolygon(QPolygonF([point(vertices[i]) for i in ids]))
        if self.training:
            p.setPen(QPen(ORANGE, 1.5, Qt.DashLine)); p.setBrush(Qt.NoBrush)
            p.drawPolygon(QPolygonF([point((vertices[i][0], vertices[i][1], self.training[0]['y_value'])) for i in (0, 1, 3, 2)]))
        self._origin(p, point((0, 0, 0)))
        origin = QPointF(rect.left()+42, rect.bottom()-38)
        for label, delta in [('U', QPointF(26, -5)), ('V', QPointF(-15, -12)), ('H', QPointF(0, -29))]:
            p.setPen(QPen(INK, 1)); p.drawLine(origin, origin+delta)
            self._text(p, origin+delta+QPointF(0, -7), label)

    def _axis_view(self, p, rect, title, training=False, top=False):
        plot = self._panel(p, rect, title)
        nominal, samples = self.nominal, self.training
        if training:
            radius = max(samples['inner_radius'], samples['outer_radius'],
                         max(samples['cone_distances'])*math.sin(math.radians(samples['cone_angle_degrees'])))
            height = max(max(samples['inner_heights']), max(samples['outer_heights'])+samples.get('outer_height_jitter_mm', 3.75), max(samples['cone_distances']))
        else:
            radius = max(nominal[k].get('radius', nominal[k].get('radius_max')) for k in ('cone', 'inner_cylinder', 'outer_cylinder'))
            height = max(nominal[k]['z_max'] for k in ('cone', 'inner_cylinder', 'outer_cylinder'))
        f = self._mapping(plot, [(-radius, -radius if top else 0), (radius, radius if top else height)])
        if training:
            p.setPen(QPen(ORANGE, 1.5)); p.setBrush(ORANGE)
            for key in ('inner', 'outer'):
                for h in samples[key+'_heights']:
                    if top:
                        p.setBrush(Qt.NoBrush); p.drawEllipse(QRectF(f(-samples[key+'_radius'], samples[key+'_radius']), f(samples[key+'_radius'], -samples[key+'_radius'])))
                    else:
                        for r in (-samples[key+'_radius'], 0, samples[key+'_radius']): p.drawEllipse(f(r, h), 2, 2)
            angle = math.radians(samples['cone_angle_degrees'])
            for distance in samples['cone_distances']:
                if not top:
                    for factor in (-1, -.5, 0, .5, 1):
                        p.drawEllipse(f(math.sin(angle*factor)*distance, math.cos(angle*factor)*distance), 2, 2)
            self._text(p, QPointF(rect.center().x(), rect.bottom()-17), 'Sample anchors · jitter/cap samples not drawn', ORANGE)
        else:
            colors = [QColor('#397dc2'), QColor('#549e98'), QColor('#8173bb')]
            for name, color in zip(('outer_cylinder', 'inner_cylinder', 'cone'), reversed(colors)):
                shape = nominal[name]; r = shape.get('radius', shape.get('radius_max'))
                p.setPen(QPen(color, 1.7)); p.setBrush(QColor(color.red(), color.green(), color.blue(), 30))
                if top:
                    if name == 'cone': r = min(r, shape['z_max']*math.tan(math.radians(shape['half_angle_degrees'])))
                    p.drawEllipse(QRectF(f(-r, r), f(r, -r)))
                elif name == 'cone':
                    heights = [shape['z_min']+(shape['z_max']-shape['z_min'])*i/40 for i in range(41)]
                    radii = [min(r, h*math.tan(math.radians(shape['half_angle_degrees']))) for h in heights]
                    p.drawPolygon(QPolygonF([f(-r0, h) for r0, h in zip(radii, heights)]+[f(r0, h) for r0, h in reversed(list(zip(radii, heights)))]))
                else:
                    p.drawRect(QRectF(f(-r, shape['z_max']), f(r, shape['z_min'])))
            self._dimension(p, f(-radius, height if not top else radius), f(radius, height if not top else radius), f'Ø {radius*2:g} mm', QPointF(0, -18))
            if not top: self._dimension(p, f(radius, 0), f(radius, height), f'{height:g} mm', QPointF(23, 0))
        self._origin(p, f(0, 0), 'Tip / 0' if not top else 'Tool axis')

    def paintEvent(self, event):
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor('#edf2f7')); p.setFont(QFont('Segoe UI', 9))
        if self.error or self.nominal is None:
            p.setPen(QColor('#a43b36')); p.drawText(self.rect().adjusted(30, 30, -30, -30), Qt.AlignCenter | Qt.TextWordWrap, self.error or 'Choose a tool profile.')
            return
        w, h = (self.width()-30)/2, (self.height()-30)/2
        panels = [QRectF(10+(i%2)*(w+10), 10+(i//2)*(h+10), w, h) for i in range(4)]
        if self.kind == 'box':
            b = self.nominal; u = b['tool_x_min'], b['tool_x_max']; v = b['tool_z_min'], b['tool_z_max']; height = b['tool_y_min'], b['tool_y_max']
            self._box_view(p, panels[0], 'Front · U / H (mm)', u, height, True)
            self._box_view(p, panels[1], 'Side · V / H (mm)', v, height, True)
            self._box_view(p, panels[2], 'Top · U / V (mm)', u, v)
            self._box_iso(p, panels[3])
        else:
            self._axis_view(p, panels[0], 'Nominal envelope · axial section (mm)')
            self._axis_view(p, panels[1], 'Nominal envelope · top (mm)', top=True)
            self._axis_view(p, panels[2], 'Training sample anchors · axial (mm)', training=True)
            self._axis_view(p, panels[3], 'Training ring radii · top (mm)', training=True, top=True)
