"""File pickers owned by the parameter window, without native Mac sheets."""
import os
import sys
from pathlib import Path

from PyQt5.QtWidgets import QFileDialog,QDialog
from pyqtgraph.parametertree.parameterTypes.file import FileParameterItem,_set_filepicker_kwargs


def parameter_file_picker(owner,options):
    """Return a selection only; accepting/cancelling never closes the owner."""
    dialog=QFileDialog(owner)
    try:
        # Set this before configuring/showing the dialog: Cocoa native panels
        # have a separate window lifecycle from the QWidget parameter editor.
        if sys.platform=='darwin':dialog.setOption(QFileDialog.DontUseNativeDialog,True)
        # Paths and titles are setter arguments, not enum names (Directory is
        # also a QFileDialog enum value); pass only picker enum/flag options.
        _set_filepicker_kwargs(dialog,**{k:options[k] for k in ('fileMode','acceptMode','options','viewMode') if k in options})
        if sys.platform=='darwin':dialog.setOption(QFileDialog.DontUseNativeDialog,True)
        dialog.setModal(True)
        dialog.setWindowTitle(options.get('windowTitle',''))
        dialog.setNameFilter(options.get('nameFilter',''))
        if options.get('directory'):dialog.setDirectory(options['directory'])
        if options.get('selectFile'):dialog.selectFile(options['selectFile'])
        if options.get('defaultSuffix'):dialog.setDefaultSuffix(options['defaultSuffix'])
        if dialog.exec()!=QDialog.Accepted:return None
        selected=dialog.selectedFiles()
        if options.get('relativeTo') is not None:
            selected=[os.path.relpath(name,options['relativeTo']) for name in selected]
        selected=[os.path.normpath(name) for name in selected]
        return selected if dialog.fileMode()==QFileDialog.ExistingFiles else (selected[0] if selected else None)
    finally:
        dialog.deleteLater()


class ParameterFileItem(FileParameterItem):
    def _retrieveFileSelection_gui(self):
        tree=self.treeWidget()
        owner=tree.window() if tree is not None else None
        options=self.param.opts.copy()
        current=self.param.value() if self.param.hasValue() else None
        if isinstance(current,list):current=current[0] if current else None
        initial=Path(current or options.get('directory') or os.getcwd()).expanduser().absolute()
        if not initial.is_dir():
            if options.get('fileMode')!='Directory':options['selectFile']=initial.name
            initial=initial.parent
        while not initial.is_dir() and initial.parent!=initial:initial=initial.parent
        if initial.is_dir():options['directory']=str(initial)
        if options.get('windowTitle') is None:options['windowTitle']=self.param.title()
        selected=parameter_file_picker(owner,options)
        if selected:self.param.setValue(selected)
