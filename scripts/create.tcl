# create.tcl - creates the mini_npu Vivado project in proj/
#
# From the repo folder:  vivado -mode batch -source scripts/create.tcl
#
# Adds the RTL and the testbenches, rebuilds the block design from bd.tcl and sets the wrapper as top.
# proj/ must not exist yet.

set proj_name mini_npu
set script_dir [file normalize [file dirname [info script]]]
set repo_dir   [file dirname $script_dir]
set proj_dir   [file join $repo_dir proj]

if {[file exists $proj_dir]} {
    error "proj/ already exists. Delete it first to create the project again."
}

# The block design uses the Zybo Z7-10 board preset, so the Digilent board files are needed.
# In batch mode Vivado does not look in the board store folder by itself, so it is added here.
set vivado_ver [version -short]
if {[info exists ::env(APPDATA)]} {
    set board_store [file join $::env(APPDATA) Xilinx Vivado $vivado_ver xhub board_store \
        xilinx_board_store XilinxBoardStore Vivado $vivado_ver boards]
    if {[file isdirectory $board_store]} {
        set_param board.repoPaths [concat [get_param board.repoPaths] [list $board_store]]
    }
}
set board_part [lindex [lsort [get_board_parts -quiet "digilentinc.com:zybo-z7-10:part0:*"]] end]
if {$board_part eq ""} {
    error "Zybo Z7-10 board files not found. Install Digilent's vivado-boards and restart Vivado."
}

create_project $proj_name $proj_dir -part xc7z010clg400-1
set_property board_part $board_part [current_project]
set_property target_language Verilog [current_project]

# The RTL is added before the block design because the mini-NPU is a module reference in it.
add_files -norecurse [glob [file join $repo_dir src *.v]]
add_files -fileset sim_1 -norecurse [glob [file join $repo_dir sim tb_*.v]]

# Block design (bd.tcl is exported from Vivado with write_bd_tcl)
source [file join $script_dir bd.tcl]
set bd_file [lindex [get_files -filter {FILE_TYPE == "Block Designs"}] 0]
add_files -norecurse [make_wrapper -files $bd_file -top]
set_property top system_wrapper [current_fileset]

update_compile_order -fileset sources_1
update_compile_order -fileset sim_1
