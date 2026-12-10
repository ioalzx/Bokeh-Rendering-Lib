function(run_cli)
    execute_process(COMMAND "${CLI}" ${ARGN} RESULT_VARIABLE status)
    if(NOT status STREQUAL "0")
        message(FATAL_ERROR "CLI failed (${status}): ${ARGN}")
    endif()
endfunction()

run_cli(--help)
foreach(kernel IN ITEMS 1 2)
    run_cli(--source "${SAMPLES}/source.jpg" --depth "${SAMPLES}/depth.png"
            --kernel "${SAMPLES}/kernel_${kernel}.png"
            --output "${OUTPUT}/bokeh kernel ${kernel}.png"
            --focus 0.4 --aperture 1 --blur-strength 0.03 --threads 4)
endforeach()
run_cli(--source "${SAMPLES}/source.jpg" --depth "${SAMPLES}/depth.png"
        --kernel "${SAMPLES}/kernel_1.png" --output "${OUTPUT}/bokeh sharp.png"
        --blur-strength 0)

execute_process(COMMAND "${VERIFY}" "${SAMPLES}/source.jpg"
    "${OUTPUT}/bokeh kernel 1.png" "${OUTPUT}/bokeh kernel 2.png" "${OUTPUT}/bokeh sharp.png"
    RESULT_VARIABLE status)
if(NOT status STREQUAL "0")
    message(FATAL_ERROR "Output verification failed (${status})")
endif()

execute_process(COMMAND "${CLI}" --source "${SAMPLES}/source.jpg" --depth "${SAMPLES}/kernel_1.png"
    --kernel "${SAMPLES}/kernel_2.png" --output "${OUTPUT}/unexpected.png"
    RESULT_VARIABLE status ERROR_VARIABLE message)
if(NOT status STREQUAL "1" OR NOT message MATCHES "equal size")
    message(FATAL_ERROR "Mismatched depth was not rejected: ${status} ${message}")
endif()
