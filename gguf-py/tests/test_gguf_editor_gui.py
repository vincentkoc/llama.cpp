import numpy as np
import pytest

from gguf import GGUFReader, GGUFValueType, GGUFWriter, Keys


@pytest.mark.parametrize(("original", "edited"), [
    (64, 64), (64, None), (64, 128), (None, 128), (64, "readd"), (64, 3), (64, "32"),
])
def test_save_alignment(tmp_path, monkeypatch, original, edited):
    pytest.importorskip("PySide6.QtWidgets")
    from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QMessageBox, QPushButton
    from gguf.scripts.gguf_editor_gui import AddMetadataDialog, GGUFEditorWindow

    app = QApplication.instance() or QApplication(["gguf-editor-test", "-platform", "offscreen"])
    source, output = tmp_path / "input.gguf", tmp_path / "output.gguf"
    writer = GGUFWriter(source, "llama")
    if original is not None:
        writer.add_custom_alignment(original)
    data = [np.array([1, 2, 3, 4], dtype=np.int8), np.array([5, 6, 7, 8], dtype=np.int8)]
    for i, values in enumerate(data):
        writer.add_tensor(f"weight{i}", values)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    window = GGUFEditorWindow()
    errors = []
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(output), ""))
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.No)
    monkeypatch.setattr(QMessageBox, "critical", lambda parent, title, message: errors.append(message))
    try:
        window.reader = GGUFReader(source)
        window.modified = True
        if edited == "readd":
            window.load_metadata()
            button, = [b for b in window.metadata_table.findChildren(QPushButton)
                       if b.text() == "Remove" and b.property("key") == Keys.General.ALIGNMENT]
            with monkeypatch.context() as dialogs:
                dialogs.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)
                button.click()
                assert Keys.General.ALIGNMENT in window.metadata_to_remove
                dialogs.setattr(AddMetadataDialog, "exec", lambda self: QDialog.DialogCode.Accepted)
                dialogs.setattr(AddMetadataDialog, "get_data", lambda self: (Keys.General.ALIGNMENT, GGUFValueType.UINT32, np.uint32(128)))
                window.add_metadata()
            edited = 128
        elif edited is None:
            window.metadata_to_remove.add(Keys.General.ALIGNMENT)
        elif isinstance(edited, str):
            window.metadata_changes[Keys.General.ALIGNMENT] = (GGUFValueType.STRING, edited)
        elif original != edited:
            window.metadata_changes[Keys.General.ALIGNMENT] = (GGUFValueType.UINT32, np.uint32(edited))
        window.save_file()
    finally:
        window.close()
        app.processEvents()

    if edited in (3, "32"):
        assert len(errors) == 1 and "general.alignment" in errors[0]
        assert not output.exists()
        return

    assert not errors
    reader = GGUFReader(output)
    assert (Keys.General.ALIGNMENT in reader.fields) == (edited is not None)
    expected_alignment = 32 if edited is None else edited
    assert reader.alignment == expected_alignment
    assert [t.data_offset - reader.data_offset for t in reader.tensors] == [0, expected_alignment]
    for tensor, values in zip(reader.tensors, data, strict=True):
        np.testing.assert_array_equal(tensor.data, values)
