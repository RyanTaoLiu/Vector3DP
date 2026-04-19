from __future__ import annotations

from typing import Set, Type, Dict, List, Union
from pathlib import Path
import importlib.util
import inspect
import importlib

from PyQt5.QtCore import QObject, QTimer
from PyQt5.QtWidgets import QAction, QMenu, QWidget
from algorithms.algorithmBase import AlgorithmBase
from algorithms.algorithmWidget import AlgorithmWidget

from utils.globalVars import ALGORITHMS_DIR


def find_algorithm_dir_categorized(root: str | Path,
                                   base_cls: Type) -> Dict:
    """
    Recursively finds subclasses of base_cls and organizes them by directory,
    returning a nested dictionary that mirrors the folder structure.
    """
    categorized_algorithms = {}
    root_path = Path(root).expanduser().resolve()

    for py_file in root_path.rglob("*.py"):
        # Ignore __init__ files
        if py_file.stem.startswith('__'):
            continue

        # Create a unique module name to avoid conflicts
        mod_name = f"_algo_{py_file.stem}_{abs(hash(py_file))}"
        spec = importlib.util.spec_from_file_location(mod_name, py_file)
        if not (spec and spec.loader):
            continue
        
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        except Exception as e:
            print(f"Skipping {py_file} due to import error: {e}")
            continue

        # Find all AlgorithmBase subclasses in the file
        classes_in_file = []
        for _, cls in inspect.getmembers(module, inspect.isclass):
            if issubclass(cls, base_cls) and cls is not base_cls:
                classes_in_file.append(cls)

        if not classes_in_file:
            continue

        # Determine the category path from the file's location
        relative_path = py_file.parent.relative_to(root_path)
        
        # Traverse the dictionary, creating nested levels for subdirectories
        current_level = categorized_algorithms
        for part in relative_path.parts:
            current_level = current_level.setdefault(part, {})
            
        # Add the found classes to a special '_classes' key at the target level
        if '_classes' not in current_level:
            current_level['_classes'] = []
        current_level['_classes'].extend(classes_in_file)
        
    return categorized_algorithms


class AlgorithmManager(QObject):
    def __init__(self, parent=None, model=None):
        super().__init__(parent)
        self.model = model
        self.algorithms_by_category = find_algorithm_dir_categorized(ALGORITHMS_DIR, AlgorithmBase)
        self.current_widget: QWidget | None = None

    def set_actions_for_menu(self, menu: QMenu):
        """Populates the menu with categorized actions and sub-menus."""
        self._populate_menu(menu, self.algorithms_by_category)

    def _populate_menu(self, parent_menu: QMenu, algorithm_dict: Dict):
        """Recursively populates a menu from a nested dictionary of algorithms."""
        # Sort items for a consistent order: folders first, then classes.
        sorted_items = sorted(algorithm_dict.items())

        for name, content in sorted_items:
            if name == '_classes':
                # Add actions for algorithms at the current level
                # Sort algorithms alphabetically by name for clarity
                sorted_classes = sorted(content, key=lambda cls: cls.name())
                for algorithm_cls in sorted_classes:
                    action = QAction(algorithm_cls.name(), self)
                    action.triggered.connect(lambda checked, alg_cls=algorithm_cls: self.trigger_action(alg_cls))
                    parent_menu.addAction(action)
            elif isinstance(content, dict):
                # This is a sub-folder, so create a submenu
                # Capitalize the folder name for better display in the menu
                submenu = parent_menu.addMenu(name.capitalize())
                # Recurse to populate the submenu
                self._populate_menu(submenu, content)

    def trigger_action(self, algorithm_cls: Type[AlgorithmBase]):
        # If a widget is already open, close it first.
        if self.current_widget is not None:
            self.current_widget.close()
            self.current_widget = None

        # Create a new widget as a top-level window (parent=None).
        self.current_widget = AlgorithmWidget(
            algorithm_cls, model=self.model, parent=self.parent()
        )
        
        # When the widget is destroyed, clear our reference to it.
        self.current_widget.destroyed.connect(self._on_widget_destroyed)
        self.current_widget.show()
        QTimer.singleShot(0, self.current_widget.auto_adjust)


    def _on_widget_destroyed(self):
        """Slot to clear the reference to the widget when it's destroyed."""
        self.current_widget = None