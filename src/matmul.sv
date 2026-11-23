`timescale 1ns / 1ps

// C[M][N] = A[M][K] * B[K][N], with signed INT8 inputs and INT32 sums.
// A and B use row-major order over 8x8 tiles. Byte 8*r+c of a tile word
// contains element [r][c]. Pad edge tiles with zero before loading memory.
// The command gives byte offsets. Align A and B to 64 bytes and C to 4 bytes.
// C is written as a contiguous row-major matrix of 32-bit words.
// The buffers must fit in their respective banks. A zero dimension is a no-op.
module matmul (
    input  logic clk,
    input  logic rst,
    input  logic valid,
    output logic ready,
    input  logic [31:0] a_base,
    input  logic [31:0] b_base,
    input  logic [31:0] c_base,
    input  logic [15:0] m,
    input  logic [15:0] n,
    input  logic [15:0] k,
    output logic done,

    // Tile word addresses. Allow two read clocks for the BRAM output register.
    // Both memory outputs hold through MMU execution.
    output logic read_enable,
    output logic [25:0] a_read_addr,
    output logic [25:0] b_read_addr,
    input  logic [7:0][7:0][7:0] a_read_data,
    input  logic [7:0][7:0][7:0] b_read_data,

    // INT32 word address. Done pulses after the final write edge.
    output logic c_write_enable,
    output logic [29:0] c_write_addr,
    output logic signed [31:0] c_write_data
);
    typedef enum logic [2:0] {IDLE, READ_TILE, WAIT_READ, START_TILE, WAIT_TILE, ACCUMULATE, STORE} state_t;
    state_t state;

    logic [15:0] n_size, k_size;
    logic [15:0] rows_left, cols_left, terms_left;
    logic [13:0] b_row_stride;
    logic [25:0] a_row_base, b_start, b_col_base;
    logic [29:0] c_band_base, c_tile_base, c_row_base;
    logic [2:0] tile_row, tile_col;
    logic first_partial;
    logic mmu_ready, mmu_done;
    wire [7:0][7:0][31:0] mmu_result;

    // Use one row of adders for all rows of the output tile.
    (* ram_style = "distributed" *) logic [255:0] partial_sums [0:7];
    wire [7:0][31:0] sum_row = partial_sums[tile_row];
    wire [7:0][31:0] result_row = mmu_result[tile_row];
    wire [7:0][31:0] next_sum_row;
    wire [2:0] last_row = (rows_left >= 16'd8) ? 3'd7 : 3'(rows_left - 1'b1);
    wire [2:0] last_col = (cols_left >= 16'd8) ? 3'd7 : 3'(cols_left - 1'b1);
    wire [29:0] next_c_band = c_band_base + (30'(n_size) << 3);

    assign ready = !rst && (state == IDLE);
    assign read_enable = !rst && (state == READ_TILE);
    assign c_write_enable = !rst && (state == STORE);
    assign c_write_addr = c_row_base + 30'(tile_col);
    assign c_write_data = sum_row[tile_col];

    mmu array (
        .clk(clk), .rst(rst), .valid(state == START_TILE), .ready(mmu_ready),
        .X(a_read_data), .Y(b_read_data), .done(mmu_done), .result(mmu_result)
    );

    for (genvar col = 0; col < 8; col++) begin : gen_sum
        assign next_sum_row[col] = result_row[col] + (first_partial ? 32'b0 : sum_row[col]);
    end

    always_ff @(posedge clk) begin
        if (!rst && state == ACCUMULATE)
            partial_sums[tile_row] <= next_sum_row;
    end

    always_ff @(posedge clk or posedge rst) begin
        if (rst) begin
            state <= IDLE;
            done <= 1'b0;
        end else begin
            done <= 1'b0;
            case (state)
                IDLE: if (valid) begin
                    if (m == 0 || n == 0 || k == 0) begin
                        done <= 1'b1;
                    end else begin
                        n_size <= n;
                        k_size <= k;
                        rows_left <= m;
                        cols_left <= n;
                        terms_left <= k;
                        b_row_stride <= 14'(({1'b0, n} + 17'd7) >> 3);
                        a_row_base <= a_base[31:6];
                        a_read_addr <= a_base[31:6];
                        b_start <= b_base[31:6];
                        b_col_base <= b_base[31:6];
                        b_read_addr <= b_base[31:6];
                        c_band_base <= c_base[31:2];
                        c_tile_base <= c_base[31:2];
                        first_partial <= 1'b1;
                        state <= READ_TILE;
                    end
                end
                READ_TILE: state <= WAIT_READ;
                WAIT_READ: state <= START_TILE;
                START_TILE: if (mmu_ready)
                    state <= WAIT_TILE;
                WAIT_TILE: if (mmu_done) begin
                    tile_row <= '0;
                    state <= ACCUMULATE;
                end
                ACCUMULATE: begin
                    if (tile_row != last_row) begin
                        tile_row <= tile_row + 1'b1;
                    end else if (terms_left > 16'd8) begin
                        terms_left <= terms_left - 16'd8;
                        a_read_addr <= a_read_addr + 1'b1;
                        b_read_addr <= b_read_addr + 26'(b_row_stride);
                        first_partial <= 1'b0;
                        state <= READ_TILE;
                    end else begin
                        tile_row <= '0;
                        tile_col <= '0;
                        c_row_base <= c_tile_base;
                        state <= STORE;
                    end
                end
                STORE: begin
                    if (tile_col != last_col) begin
                        tile_col <= tile_col + 1'b1;
                    end else if (tile_row != last_row) begin
                        tile_col <= '0;
                        tile_row <= tile_row + 1'b1;
                        c_row_base <= c_row_base + 30'(n_size);
                    end else if (rows_left <= 16'd8 && cols_left <= 16'd8) begin
                        done <= 1'b1;
                        state <= IDLE;
                    end else begin
                        terms_left <= k_size;
                        first_partial <= 1'b1;
                        state <= READ_TILE;
                        if (cols_left > 16'd8) begin
                            cols_left <= cols_left - 16'd8;
                            a_read_addr <= a_row_base;
                            b_col_base <= b_col_base + 1'b1;
                            b_read_addr <= b_col_base + 1'b1;
                            c_tile_base <= c_tile_base + 30'd8;
                        end else begin
                            rows_left <= rows_left - 16'd8;
                            cols_left <= n_size;
                            a_row_base <= a_read_addr + 1'b1;
                            a_read_addr <= a_read_addr + 1'b1;
                            b_col_base <= b_start;
                            b_read_addr <= b_start;
                            c_band_base <= next_c_band;
                            c_tile_base <= next_c_band;
                        end
                    end
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
