"""Small offscreen input driver for testing runtime-only Qt distributions."""
from PySide6.QtCore import QEvent,QPointF,Qt
from PySide6.QtGui import QMouseEvent,QKeyEvent
from PySide6.QtWidgets import QApplication


class Events:
    @staticmethod
    def send(widget,event,pos,button,buttons):
        local=QPointF(pos)
        screen=QPointF(widget.mapToGlobal(pos))
        QApplication.sendEvent(widget,QMouseEvent(event,local,screen,button,buttons,Qt.NoModifier))

    @classmethod
    def mousePress(cls,widget,button,pos):
        cls.send(widget,QEvent.MouseButtonPress,pos,button,button)

    @classmethod
    def mouseRelease(cls,widget,button,pos):
        cls.send(widget,QEvent.MouseButtonRelease,pos,button,Qt.NoButton)

    @classmethod
    def mouseMove(cls,widget,pos):
        cls.send(widget,QEvent.MouseMove,pos,Qt.NoButton,Qt.LeftButton)

    @classmethod
    def mouseClick(cls,widget,button,pos):
        cls.mousePress(widget,button,pos)
        cls.mouseRelease(widget,button,pos)

    @staticmethod
    def keyClick(widget,key):
        for kind in (QEvent.KeyPress,QEvent.KeyRelease):
            QApplication.sendEvent(widget,QKeyEvent(kind,key,Qt.NoModifier))
