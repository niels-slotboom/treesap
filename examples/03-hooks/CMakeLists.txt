set(SOURCES_EXAMPLE_03_HOOKS
    main.cpp
)

set(HEADERS_EXAMPLE_03_HOOKS
    aliases.hpp
    PseudoWaveEqnRHS.hpp
)


set_source_files_properties(${SOURCES_EXAMPLE_03_HOOKS} PROPERTIES LANGUAGE CUDA)

add_executable(example-03-hooks ${SOURCES_EXAMPLE_03_HOOKS} ${HEADERS_EXAMPLE_03_HOOKS})

target_include_directories(example-03-hooks PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

target_link_libraries(example-03-hooks PRIVATE amrex treesap)