"""Reference platform and fixed head rotated together about H (global yaw)."""
import math

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PyQt5.QtWidgets import QWidget


class ToolPlatformView(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.nominal = None
        self.yaw = 0.
        self.tip_height = 20.
        self.platform_width, self.platform_depth = 256., 256.
        self.setMinimumSize(540, 360)

    def set_profile(self, nominal, yaw=0., tip_height=20.):
        self.nominal, self.yaw, self.tip_height = nominal, yaw, tip_height
        self.update()

    def _text(self, p, xy, text, color='#243447'):
        p.setPen(QColor(color))
        p.drawText(QRectF(xy.x()-90, xy.y()-12, 180, 24), Qt.AlignCenter, text)

    def paintEvent(self, event):
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor('#edf2f7')); p.setFont(QFont('Segoe UI', 9))
        if self.nominal is None:
            p.setPen(QColor('#a43b36')); p.drawText(self.rect(), Qt.AlignCenter, 'Enter valid rectangular head dimensions.'); return
        angle = math.radians(self.yaw); c, s = math.cos(angle), math.sin(angle)
        rotate = lambda point: np.array([c*point[0]-s*point[1], s*point[0]+c*point[1], point[2]])
        b = self.nominal
        bed = [rotate((u, v, 0)) for u, v in [(-128,-128),(128,-128),(128,128),(-128,128)]]
        # In the printer/reference frame, tool V is -Y and H is +Z.
        body = [rotate((u,-v,h+self.tip_height)) for h in (b['tool_y_min'],b['tool_y_max'])
                for v in (b['tool_z_min'],b['tool_z_max']) for u in (b['tool_x_min'],b['tool_x_max'])]
        panels = [QRectF(10,10,(self.width()-30)/2,self.height()-92),
                  QRectF(20+(self.width()-30)/2,10,(self.width()-30)/2,self.height()-92)]
        for index, rect in enumerate(panels):
            p.setPen(QColor('#d8e1ec')); p.setBrush(QColor('white')); p.drawRoundedRect(rect, 7, 7)
            p.setPen(QColor('#243447'))
            p.drawText(rect.adjusted(12,8,-8,-8), Qt.AlignTop|Qt.AlignLeft,
                       'Top · tool + platform' if index == 0 else 'Isometric · fixed normal')
            project = (lambda q: (q[0],q[1])) if index == 0 else (lambda q: (.8*q[0]-.6*q[1],q[2]+.3*q[0]+.4*q[1]))
            points = [project(q) for q in bed+body]
            lo=np.min(points,axis=0);hi=np.max(points,axis=0);mid=(lo+hi)/2
            plot=rect.adjusted(55,32,-55,-30);scale=min(plot.width()/max(hi[0]-lo[0],1),plot.height()/max(hi[1]-lo[1],1))*.86
            def f(point):
                x,y=project(point);return QPointF(plot.center().x()+(x-mid[0])*scale,plot.center().y()-(y-mid[1])*scale)
            p.setPen(QPen(QColor('#8a98a7'),1.3));p.setBrush(QColor(170,184,195,32));p.drawPolygon(QPolygonF([f(q) for q in bed]))
            p.setPen(QPen(QColor('#dce3ea'),.7))
            for a in range(-96,128,32):
                p.drawLine(f(rotate((a,-128,0))),f(rotate((a,128,0))))
                p.drawLine(f(rotate((-128,a,0))),f(rotate((128,a,0))))
            p.setPen(QPen(QColor('#2563a8'),1.5));p.setBrush(QColor(37,99,168,36))
            for ids in (((0,1,3,2),) if index == 0 else ((0,1,3,2),(4,5,7,6),(0,1,5,4),(1,3,7,5),(3,2,6,7),(2,0,4,6))):
                p.drawPolygon(QPolygonF([f(body[i]) for i in ids]))
            origin=f((0,0,0));p.setPen(QPen(QColor('#94a3b8'),1,Qt.DashLine))
            for label,point in [('X ref',(180,0,0)),('Y ref',(0,180,0))]:
                end=f(point);p.drawLine(origin,end);self._text(p,end+QPointF(0,-10),label,'#6b7280')
            for label,point,color in [('+U',(112,0,0),'#187454'),('-V',(0,112,0),'#8a4db2')]:
                end=f(rotate(point));p.setPen(QPen(QColor(color),2));p.drawLine(origin,end)
                self._text(p,end+QPointF(0,-12),label,color)
            tip=f((0,0,self.tip_height));p.setPen(QPen(QColor('#d43d3d'),2))
            p.drawLine(tip+QPointF(-4,0),tip+QPointF(4,0));p.drawLine(tip+QPointF(0,-4),tip+QPointF(0,4))
            if index == 1:
                top=f((0,0,self.tip_height+b['tool_y_max']+15));p.drawLine(tip,top);self._text(p,top+QPointF(0,-12),'+Z / H','#d43d3d')
            self._text(p,QPointF(rect.center().x(),rect.bottom()-15),'Reference bed: 256 × 256 mm')
        p.setPen(QColor('#243447'))
        p.drawText(QRectF(12,self.height()-78,self.width()-24,74),Qt.AlignCenter|Qt.TextWordWrap,
            f'Initial frame yaw θ = {self.yaw:g}°. Equivalent exported part yaw = {-self.yaw:g}°.\n'
            'Platform X = U; platform Y = −V; Z = H. Dashed axes stay with the reference part.\n'
            'Reference drawing only; part/bed fit and collisions are checked separately.')
