# Flow solver libraries for the WAKE3D overset driver, see doc/wake3d.md.
# WAKE3D takes a solver that exports driver_interface_bounding_box_intersection for the
# off-body solver, hence one library per role (same sources).
option(ENABLE_WAKE3D "Build the WAKE3D solver interface" ON)

if (ENABLE_WAKE3D)
  foreach(lib nekrs-wake3d nekrs-wake3d-offbody)
    add_library(${lib} SHARED src/wake3d/wake3dInterface.cpp src/wake3d/elementMap.cpp)
    set_target_properties(${lib} PROPERTIES LINKER_LANGUAGE CXX)
    target_include_directories(${lib} PRIVATE
      src/wake3d $<TARGET_PROPERTY:nekrs-lib,INCLUDE_DIRECTORIES>)
    target_link_libraries(${lib} PRIVATE nekrs-lib std::filesystem ${CMAKE_DL_LIBS})
    install(TARGETS ${lib} LIBRARY DESTINATION lib)
  endforeach()
  target_compile_definitions(nekrs-wake3d-offbody PRIVATE WAKE3D_OFF_BODY)
endif()
