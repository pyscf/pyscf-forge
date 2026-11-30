# Build the selected-CI helper library

add_library (clib_qcsel SHARED fci_fast.c)
set_target_properties (clib_qcsel PROPERTIES
    CLEAN_DIRECT_OUTPUT 1
    LIBRARY_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}
    OUTPUT_NAME "qcsel")
