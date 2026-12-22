"""Reproducible non-interactive export with the same engine and default grade as the UI."""
from pathlib import Path
from dataclasses import replace
import darkroom
import engine


def run(source, directory, *, target='vivid', output='jpeg', jpeg_quality=engine.DEFAULT_JPEG_QUALITY):
    directory = Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    model = engine.Engine()
    grade = darkroom.Grade(target=target,grain=0) if target!='vivid' else darkroom.DEFAULT
    photo = engine.load(Path(source),spectral=grade.spectral)
    result = model.auto_exposure(photo,grade=grade)
    grade = replace(grade,ev=result.ev)
    engine.export(model,photo,grade,None,directory,lambda *_:None,lambda:False,
                  output=output,jpeg_quality=jpeg_quality)
    return 0
