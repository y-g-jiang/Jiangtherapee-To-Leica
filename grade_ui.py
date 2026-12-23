from PySide6.QtCore import Qt,QRectF,QPointF,Signal
from PySide6.QtGui import QColor,QPainter,QPainterPath,QPen
from PySide6.QtWidgets import QWidget,QVBoxLayout,QHBoxLayout,QLabel,QSlider,QPushButton,QTabWidget,QComboBox,QDoubleSpinBox,QScrollArea,QCheckBox
import numpy as np
import darkroom as dr
from m9_grain import ANCHORS

COLORS=('#dfded1','#ed856e','#80c4a3','#89b7ed')
NAMES=('总明度','红通道','绿通道','蓝通道')
ZONES=('深阴影','阴影','中灰','亮部','高光')

def screen(value):return np.where(value<=.0031308,12.92*value,1.055*np.maximum(value,0)**(1/2.4)-.055)
def linear(value):return np.where(value<=.04045,value/12.92,((value+.055)/1.055)**2.4)

class Plot(QWidget):
    def __init__(self,editor):
        super().__init__();self.editor=editor;self.drag=False;self.setMinimumHeight(145);self.setMaximumHeight(196);self.setAccessibleName('影调曲线');self.setToolTip('拖动节点调整输出。横轴为输入，纵轴为输出；黑白端点固定。')
    def box(self):return QRectF(self.rect()).adjusted(11,9,-11,-9)
    def paintEvent(self,event):
        paint=QPainter(self);paint.setRenderHint(QPainter.Antialiasing);area=self.box();paint.fillRect(area,QColor('#1c2021'));paint.setPen(QPen(QColor('#373e3e'),1))
        for frac in (.25,.5,.75):
            xpos=area.left()+frac*area.width();ypos=area.top()+frac*area.height();paint.drawLine(QPointF(xpos,area.top()),QPointF(xpos,area.bottom()));paint.drawLine(QPointF(area.left(),ypos),QPointF(area.right(),ypos))
        paint.setPen(QPen(QColor('#686f6f'),1,Qt.DashLine));paint.drawLine(area.bottomLeft(),area.topRight());channel=self.editor.channel.currentIndex();points=self.editor.points[channel];color=QColor(COLORS[channel]);axes=np.linspace(0,1,161);indices=(linear(axes)*65536).astype('int32').clip(0,65535)
        levels=axes if tuple(points)==dr.KNOTS else screen(np.interp(linear(axes),np.array(dr.KNOTS)/10000,np.array(points)/10000)) if self.editor.deferred else screen(dr.curve(tuple(points))[0][indices].astype('f')/65536);path=QPainterPath()
        for idx,(xx,yy) in enumerate(zip(axes,levels)):
            pos=QPointF(area.left()+xx*area.width(),area.bottom()-yy*area.height());path.moveTo(pos) if idx==0 else path.lineTo(pos)
        paint.setPen(QPen(color,2));paint.drawPath(path)
        for idx,(xx,yy) in enumerate(zip(dr.KNOTS,points)):
            pos=QPointF(area.left()+float(screen(xx/10000))*area.width(),area.bottom()-float(screen(yy/10000))*area.height());selected=idx==self.editor.zone.currentIndex()+1;paint.setBrush(color if selected else QColor('#242728'));radius=5 if selected else 3;paint.drawEllipse(pos,radius,radius)
    def mousePressEvent(self,event):
        if event.button()!=Qt.LeftButton:return
        self.drag=True;self.editor.pressed.emit();frac=(event.position().x()-self.box().left())/self.box().width();idx=int(np.argmin(np.abs(screen(np.array(dr.KNOTS[1:-1])/10000)-frac)))+1;self.editor.zone.setCurrentIndex(idx-1);self.move_point(event.position())
    def move_point(self,pos):
        frac=np.clip((self.box().bottom()-pos.y())/self.box().height(),0,1);self.editor.set_level(round(float(linear(frac))*10000))
    def mouseMoveEvent(self,event):
        if self.drag:self.move_point(event.position())
    def mouseReleaseEvent(self,event):
        if self.drag:self.drag=False;self.editor.released.emit()

class Controls(QTabWidget):
    profile_changed=Signal()
    changed=Signal();pressed=Signal();released=Signal();deferred=False
    def __init__(self):
        super().__init__();self.points=[list(dr.KNOTS) for _ in range(4)];self.sliders={};self.readouts={};self.layouts=[]
        for name in ('基础','成片','曲线','质感'):
            page=QWidget();layout=QVBoxLayout(page);layout.setContentsMargins(4,7,4,4);layout.setSpacing(4 if name=='基础' else 7);scroll=QScrollArea();scroll.setFrameShape(QScrollArea.NoFrame);scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff);scroll.setWidgetResizable(True);scroll.setWidget(page);self.addTab(scroll,name);self.layouts.append(layout)
        row=QHBoxLayout()
        self.profile=QComboBox()
        self.profile.setAccessibleName('显影模式')
        self.profile.addItem('徕卡生动','vivid')
        self.profile.setItemData(0,'沿用 1.3.2 徕卡生动的 RAW 显影、高光恢复和四相位选边。',Qt.ToolTipRole)
        self.profile.addItem('真 M9','m9')
        import m9_spectral
        external=(m9_spectral.ROOT/'m9-profiles'/'M10-R.csv').is_file()
        self.profile.addItem('M10-R  ·  外部响应' if external else 'M10-R  ·  固件双光源标定','m10r')
        self.profile.setItemData(1,'默认按 M9 的 D65 通道比例标定 KAF-18500。白平衡由机身算法从光谱采样计算。',Qt.ToolTipRole)
        self.profile.setItemData(2,'使用外部 M10-R.csv 的通道比例。' if external else
            '用 M10-R 固件的 2850 K 和 6807 K 矩阵标定估计光谱。白平衡和显影使用同一响应。',Qt.ToolTipRole)
        self.layouts[0].addWidget(self.profile)
        self.balance_info=QLabel()
        self.balance_info.setObjectName('micro')
        self.balance_info.setWordWrap(True)
        self.balance_info.setToolTip('对白平衡前的目标传感器采样值计算一次。增益以绿色为 1。')
        self.balance_info.hide()
        self.layouts[0].addWidget(self.balance_info)
        self.strength_label=QLabel('风格强度')
        self.grain_modes={'vivid':dr.DEFAULT.grain,'m9':0,'m10r':0}
        self.previous_profile='vivid'
        self.auto=QCheckBox('自动增益')
        self.auto.setChecked(True)
        self.auto.setToolTip('按原片亮度匹配曝光。关闭后以 0 EV 为起点，保留手动补偿和自动白平衡。')
        self.home=QPushButton('回到 0 EV')
        self.home.setAccessibleName('恢复本张照片的默认曝光')
        self.home.setObjectName('exposureHome')
        self.home.setCursor(Qt.PointingHandCursor)
        self.home.clicked.connect(lambda:self.sliders['ev'].setValue(self.default_ev))
        row.addWidget(self.auto)
        row.addStretch()
        row.addWidget(self.home)
        self.layouts[0].addLayout(row)
        self.default_ev=0
        cfg=[('ev','曝光',-300,300,0),('shoulder','高光压缩',0,100,0),
             ('chroma','降彩噪',0,100,0),('strength','风格强度',0,100,0),
             ('brightness','亮度',-100,100,1),('contrast','对比度',-95,200,1),
             ('vibrance','自然饱和度',-100,100,1),('saturation','最终饱和度',-100,100,1)]
        for key,name,low,high,tab in cfg:
            if key=='strength':
                self.layouts[tab].addSpacing(3)
                label=self.look_label=QLabel('自动调色');label.setObjectName('micro')
                self.layouts[tab].addWidget(label)
            row=QHBoxLayout();row.addWidget(self.strength_label if key=='strength' else QLabel(name));row.addStretch();text=QLabel('');text.setObjectName('micro');row.addWidget(text);layout=self.layouts[tab];layout.addLayout(row);slider=QSlider(Qt.Horizontal);slider.setAccessibleName(name);slider.setRange(low,high);slider.setPageStep(10);slider.setMinimumHeight(20);layout.addWidget(slider);self.sliders[key]=slider;self.readouts[key]=text;slider.valueChanged.connect(self.emit_change);slider.sliderReleased.connect(self.released)
        row=QHBoxLayout();self.layouts[1].addLayout(row)
        for name,idx in [('调阴影',1),('调高光',4)]:
            btn=QPushButton(name);row.addWidget(btn);btn.clicked.connect(lambda checked=False,value=idx:self.open_curve(0,value))
        note=QLabel('单独调红、绿、蓝，请打开通道曲线。');note.setObjectName('micro');note.setWordWrap(True);self.layouts[1].addWidget(note);btn=QPushButton('打开通道曲线');btn.clicked.connect(lambda:self.open_curve(1,2));self.layouts[1].addWidget(btn)
        layout=self.layouts[2];self.channel=QComboBox();self.channel.setAccessibleName('曲线通道');self.channel.addItems(NAMES);layout.addWidget(self.channel);self.zone=QComboBox();self.zone.setAccessibleName('曲线控制点');self.zone.addItems(ZONES);self.zone.setCurrentIndex(2);self.plot=Plot(self);layout.addWidget(self.plot);row=QHBoxLayout();row.addWidget(self.zone);self.level=QDoubleSpinBox();self.level.setAccessibleName('节点输出百分比');self.level.setDecimals(2);self.level.setSingleStep(.1);self.level.setSuffix(' %');self.level.setKeyboardTracking(False);row.addWidget(self.level);layout.addLayout(row);self.info=QLabel();self.info.setObjectName('micro');layout.addWidget(self.info);btn=QPushButton('重置当前曲线');btn.clicked.connect(self.reset_curve);layout.addWidget(btn)
        self.sliders['strength'].setValue(dr.DEFAULT.strength)
        self.sliders['strength'].setToolTip('0% 关闭自动调色，保留基础显影和成片调节。')
        self.sliders['chroma'].setValue(dr.DEFAULT.chroma);layout=self.layouts[3];layout.addWidget(QLabel('M9 颗粒'));self.grain=QComboBox();self.grain.setAccessibleName('M9 颗粒浓度')
        for slider in self.sliders.values():slider.sliderPressed.connect(self.pressed)
        for name,value in (('关闭',0),('轻柔',55),('标准',100),('浓郁',140)):self.grain.addItem(name,value)
        self.grain.setCurrentIndex(self.grain.findData(dr.DEFAULT.grain));layout.addWidget(self.grain);layout.addWidget(QLabel('颗粒 ISO'));self.iso=QComboBox();self.iso.setAccessibleName('颗粒 ISO');self.iso.addItem('跟随拍摄 ISO',0)
        for iso in ANCHORS[:,0]:self.iso.addItem('ISO '+str(int(iso)),int(iso))
        layout.addWidget(self.iso);self.grain.currentIndexChanged.connect(self.emit_change);self.iso.currentIndexChanged.connect(self.emit_change)
        for layout in self.layouts:layout.addStretch()
        self.profile.currentIndexChanged.connect(self.switch_profile)
        self.channel.currentIndexChanged.connect(self.refresh);self.zone.currentIndexChanged.connect(self.refresh);self.level.valueChanged.connect(lambda value:self.set_level(round(value*100)));self.refresh();self.emit_change()
    def switch_profile(self):
        mode=self.profile.currentData()
        enabled=mode!='vivid'
        self.balance_info.setVisible(enabled)
        self.balance_info.setText('光谱自动白平衡')
        label='M10-R' if mode=='m10r' else 'M9'
        self.look_label.setText(label+' 显影  ·  JTL 仅调明暗' if enabled else '自动调色')
        title='重打光强度' if enabled else '风格强度'
        self.strength_label.setText(title)
        slider=self.sliders['strength']
        slider.setAccessibleName(title)
        slider.setToolTip('0% 保留目标相机的色彩和影调，关闭 JTL 局部明暗。' if enabled else '0% 关闭自动调色。')
        self.grain_modes[self.previous_profile]=self.grain.currentData()
        self.previous_profile=mode
        self.grain.blockSignals(True)
        self.grain.setCurrentIndex(self.grain.findData(self.grain_modes[mode]))
        self.grain.blockSignals(False)
        self.profile_changed.emit()
    def open_curve(self,channel,zone):self.channel.setCurrentIndex(channel);self.zone.setCurrentIndex(zone);self.setCurrentIndex(2)
    def refresh(self,*_):
        idx=self.zone.currentIndex()+1;points=self.points[self.channel.currentIndex()];self.level.blockSignals(True);self.level.setRange(points[idx-1]/100,points[idx+1]/100);self.level.setValue(points[idx]/100);self.level.blockSignals(False);self.info.setText(f'线性输入 {dr.KNOTS[idx]/100:.2f}%  →  输出 {points[idx]/100:.2f}%');self.plot.update()
    def set_level(self,value):
        idx=self.zone.currentIndex()+1;points=self.points[self.channel.currentIndex()];value=max(points[idx-1],min(value,points[idx+1]));
        if points[idx]!=value:points[idx]=value;self.refresh();self.changed.emit()
    def reset_curve(self):self.points[self.channel.currentIndex()]=list(dr.KNOTS);self.refresh();self.changed.emit()
    def exposure_default(self,ev,*,pending=False,keep_compensation=True):
        slider=self.sliders['ev']
        offset=slider.value()-self.default_ev if keep_compensation else 0
        self.default_ev=ev
        title=f'回到 {ev/100:+.2f} EV' if self.auto.isChecked() else '回到 0 EV'
        self.home.setText('计算中…' if pending else title)
        self.home.setToolTip('只恢复本张照片的初始曝光，保留其他调节。')
        slider.blockSignals(True)
        slider.setValue(ev+offset)
        slider.blockSignals(False)
        self.update_readouts()
        if pending:self.home.setEnabled(False)

    def metering(self,busy):
        for slider in self.sliders.values():slider.setEnabled(not busy)
        for widget in (self.profile,self.grain,self.iso,self.channel,self.zone,self.level,self.plot):
            widget.setEnabled(not busy)
        for i in range(1,self.count()):self.setTabEnabled(i,not busy)
        if busy:self.setCurrentIndex(0)
    def reset(self):
        for key,slider in self.sliders.items():slider.blockSignals(True);slider.setValue(self.default_ev if key=='ev' else getattr(dr.DEFAULT,key));slider.blockSignals(False)
        for combo,value in ((self.grain,0 if self.profile.currentData()!='vivid' else dr.DEFAULT.grain),(self.iso,dr.DEFAULT.grain_iso)):combo.blockSignals(True);combo.setCurrentIndex(combo.findData(value));combo.blockSignals(False)
        self.points=[list(dr.KNOTS) for _ in range(4)];self.refresh();self.emit_change()
    def emit_change(self,*_):
        self.update_readouts()
        self.changed.emit()
    def update_readouts(self):
        self.home.setEnabled(self.sliders['ev'].value()!=self.default_ev)
        for key,slider in self.sliders.items():
            value=slider.value();self.readouts[key].setText(f'{value/100:+.2f} EV' if key=='ev' else f'{value}%' if slider.minimum()==0 else f'{value:+d}%' if value else '0%')
    def settings(self):return dr.Grade(target=self.profile.currentData(),**{key:slider.value() for key,slider in self.sliders.items()},curves=tuple(tuple(points) for points in self.points),grain=self.grain.currentData(),grain_iso=self.iso.currentData())
