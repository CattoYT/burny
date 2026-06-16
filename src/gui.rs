use gpui::{
    App, Application, Bounds, Context, SharedString, Window, WindowBounds, WindowOptions, div,
    prelude::*, px, rgb, size,
};

use crate::model::{self, ModelConfig};

struct HelloWorld {
    text: SharedString,
    loaded_model: bool,
}

impl Render for HelloWorld {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .flex()
            .flex_col()
            .gap_3()
            .bg(rgb(0x505050))
            .size(px(1000.0))
            .justify_center()
            .items_center()
            .shadow_lg()
            .border_1()
            .border_color(rgb(0x0000ff))
            .text_xl()
            .text_color(rgb(0xffffff))
            .child(format!("Hello, {}!", &self.text))
            .child(div().flex().gap_2().child(
                div().size_8().bg(gpui::red()), // .on_click(_cx.listener(|_, _, window, cx| {
                                                //     model::init_model();
                                                //     cx.entity().update(cx, |this, cx| {
                                                //         this.loaded_model = true;
                                                //         cx.notify();
                                                //     })
                                                // })),
            ))
            .child(match self.loaded_model {
                false => format!("Spawn model"),
                true => format!("Model already exists"),
            })
            .id("model_init")
            .on_click(_cx.listener(|this, _, _window, cx| {
                std::thread::spawn(|| {
                    model::init_model(); //i think this is necessary idk when i didnt have it the gui had a fucking seizure
                });
                this.loaded_model = true;
                cx.notify();
            }))
    }
}

pub fn spawn_gui() {
    Application::new().run(|cx: &mut App| {
        let bounds = Bounds::centered(None, size(px(500.), px(500.0)), cx);
        cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                ..Default::default()
            },
            |_, cx| {
                cx.new(|_| HelloWorld {
                    text: "World".into(),
                    loaded_model: false,
                })
            },
        )
        .unwrap();
    });

    // the gui is blocking btw
}
